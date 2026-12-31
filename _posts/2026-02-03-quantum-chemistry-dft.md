---
layout: post
title: "Quantum Chemistry and DFT"
date: 2026-02-03
last_updated: 2026-12-31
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

Suppose we are given the atom types and 3D coordinates of a molecule. Can we predict its properties, e.g., the total energy, atomic forces, and electron density, without conducting an experiment? In principle, we can compute all of these quantities by solving the Schrödinger equation.

As a concrete example, consider a hydrogen molecule (H<sub>2</sub>). What happens to the energy of the system as we vary the distance between the two hydrogen atoms?

{% include animation.liquid path="assets/img/blog/qc_bond.webp" still="assets/img/blog/qc_bond-still.webp" alt="Left: two purple glass-like electron clouds, each with a dark nucleus inside, approach and merge into one egg-shaped cloud. Right: a dot moves along the energy curve, down into a well at 0.74 angstrom, up the steep wall, and back to the bottom." caption="Two hydrogen atoms form a molecule. Left: the two protons (dark), their distance \(R\), and the cloud of the two electrons, drawn as three nested surfaces of constant density. Right: the energy at that distance, relative to two separate atoms. The minimum is at 0.74 Å and lies 109 kcal/mol below zero." %}

In the left panel, the two black dots indicate the positions of the protons and the purple surfaces visualize the electron density. We denote the distance between the two protons by $$R$$.

For each value of $$R$$, we fix the positions of the protons and compute the ground-state energy of the system. Plotting this energy as a function of $$R$$ gives the curve on the right, where we set the energy of two isolated hydrogen atoms to zero. As we decrease $$R$$, the energy initially decreases, indicating that it is energetically favorable to form a bond. However, if we further decrease $$R$$, the repulsion between the two nuclei leads to a rapid increase in energy.

Why are we interested in this function? Its minimizer gives the equilibrium bond length, and the depth of the minimum gives the energy required to dissociate the molecule. Furthermore, we can compute the force by taking the negative derivative of the energy and estimate the vibrational frequency from its second derivative at the minimum. For a general molecule, the input to this function consists of the coordinates of all the atoms. This is the function we typically approximate when training a machine learning force field.

The main difficulty in solving the Schrödinger equation is the dimensionality of its solution, called the *wavefunction*. For a system with $$N$$ electrons, the spatial component of the wavefunction is defined on $$\mathbb{R}^{3N}$$. Although the input dimension increases linearly with the number of electrons, the number of values required to represent the function on a grid increases exponentially. Moreover, we can only indirectly observe the wavefunction through quantities such as energies, electron densities, and spectra.

Two families of methods tackle this problem, and they differ in what they approximate:

- **Wavefunction theory** (Hartree-Fock, coupled cluster, and others) keeps the wavefunction and gives it a structured form.
- **Density functional theory** (DFT) replaces the wavefunction with the electron density, a function in three dimensions that determines all ground-state properties.

Both approaches are actively studied in the ML community. In this post, I will use H<sub>2</sub> as a running example to explain what we approximate in each approach. The advantage of considering such a simple molecule is that we can actually solve the problem to high accuracy and compare the resulting energy curve with those obtained from Hartree-Fock and DFT.

Starting from the Schrödinger equation for the molecule, we will first fix the nuclei and consider several examples with a single electron. By adding the second electron, we will see why we need an approximation, how to formulate the problem as an optimization problem, and how the self-consistent field iteration arises in practice. I assume familiarity with basic concepts in ML such as parameterized models, loss functions, and marginal distributions.

## The Two Electrons of H<sub>2</sub>

Each hydrogen atom brings one proton and one electron. The molecule therefore has four particles: two protons with charge $$+1$$, and two electrons with charge $$-1$$. The protons alone would fly apart. The electrons hold them together, and most of this post is about what these two electrons do.

What does it mean for the electron density to be high near a proton? Suppose that we repeatedly prepare the molecule in the same state and measure the positions of the two electrons. In each measurement, we obtain two points. By aggregating these points over many measurements, we obtain the electron density shown in the figure. For example, at the equilibrium bond length, the expected numbers of electrons inside the three surfaces are 1.6, 1.0, and 0.3, respectively, from the outermost to the innermost surface.

When the two atoms are far apart, we expect to find one electron near each proton. Can we then associate each electron with a particular proton in H<sub>2</sub>? The two electrons are indistinguishable, and by symmetry, either electron is equally likely to be found on either side of the molecule. We will use the indices 1 and 2 simply to denote their coordinates.

Now suppose that we observe one electron near the left proton. How does this observation affect the distribution of the other electron? Since the two electrons repel each other, we expect them to be farther apart than if their positions were independent. In fact, the average distance between the electrons in H<sub>2</sub> is 1.15 Å. If we instead drew the two positions independently from the electron density, the average distance would be 1.08 Å. The difference may look small, but we will see that it accounts for a significant part of the bond energy.

In the pictures of the molecule, protons are dark, and a rose bead is an electron found at one place.

## The Equation Behind the Curve

In the language of probability, the electron density gives us a marginal distribution up to normalization, whereas answering the last question requires the joint distribution. How do we obtain this joint distribution?

Consider $$N$$ electrons at positions $$\mathbf{r}_i \in \mathbb{R}^3$$ and $$M$$ nuclei at positions $$\mathbf{R}_A \in \mathbb{R}^3$$. The **wavefunction** $$\Psi(\mathbf{r}_1, \ldots, \mathbf{r}_N, \mathbf{R}_1, \ldots, \mathbf{R}_M)$$ assigns a number to every arrangement of all the particles, and $$\lvert\Psi\rvert^2$$ is the joint probability density of finding them there.[^spin] The states of definite energy solve an eigenvalue problem:

> **The Schrödinger equation.**
>
> $$\hat{H}\,\Psi = E\,\Psi$$
>
> The Hamiltonian $$\hat{H}$$ is what we know. It is an operator that encodes how the particles move and interact. The wavefunction $$\Psi$$ is the unknown, and the energy $$E$$ is what we want.
{: .block-definition }

Applying $$\hat{H}$$ to $$\Psi$$ returns the same function scaled by $$E$$. For nuclei with masses $$m_A$$ and charges $$Z_A$$, the Hamiltonian is a sum of five terms:

$$\begin{aligned}
\hat{H} = \; & \underbrace{-\sum_i \frac{1}{2}\nabla_i^2}_{\text{electron kinetic}} \; \underbrace{- \sum_A \frac{1}{2m_A}\nabla_A^2}_{\text{nuclear kinetic}} \\[6pt]
& + \underbrace{\sum_{i<j} \frac{1}{\lvert\mathbf{r}_i - \mathbf{r}_j\rvert}}_{\text{electrons repel}} \; \underbrace{- \sum_{i,A} \frac{Z_A}{\lvert\mathbf{r}_i - \mathbf{R}_A\rvert}}_{\text{nuclei attract electrons}} + \underbrace{\sum_{A<B} \frac{Z_A Z_B}{\lvert\mathbf{R}_A - \mathbf{R}_B\rvert}}_{\text{nuclei repel}}
\end{aligned}$$

We use atomic units throughout.[^atomicunits] The first line is kinetic energy, where $$\nabla_i^2$$ is the Laplacian, i.e., the sum of the second derivatives with respect to the three coordinates of electron $$i$$. The second line is potential energy, and it depends only on the distances between the particles.

Why does a second derivative describe kinetic energy? In quantum mechanics, a wave $$\sin(kx)$$ describes a particle whose momentum has magnitude $$k$$, so a shorter wavelength corresponds to a faster particle. Applying $$-\frac{1}{2}\frac{d^2}{dx^2}$$ to this wave multiplies it by $$\frac{1}{2}k^2$$, which is the familiar kinetic energy $$\frac{1}{2}p^2$$ of a particle with unit mass and momentum $$p = k$$.

The Schrödinger equation has many solutions, one for each possible state. The one with the lowest energy is the **ground state**, and it is the one we want.

### Holding the nuclei fixed

A proton is approximately 1836 times as massive as an electron, and the other nuclei are even heavier. Hence, it is reasonable in many cases to assume that the electrons adjust to a change in the positions of the nuclei on a much shorter time scale than that of the nuclear motion.

This motivates the **Born-Oppenheimer approximation**. We first fix the positions of the nuclei and solve the Schrödinger equation for the electrons. We can then use the resulting energy as a function of the nuclear positions to describe the motion of the nuclei. This is exactly how we obtained each point on the curve in the introduction.

With fixed nuclei, their kinetic energy drops out, and their repulsion is a constant that we can add at the end. An equation for the electrons alone remains:

> **Electronic Schrödinger equation.** For fixed nuclei,
>
> $$\hat{H}_{\text{elec}}\,\Psi(\mathbf{r}_1, \ldots, \mathbf{r}_N) = E_{\text{elec}}\,\Psi(\mathbf{r}_1, \ldots, \mathbf{r}_N)$$
>
> $$\hat{H}_{\text{elec}} = \underbrace{-\sum_{i} \frac{1}{2}\nabla_i^2}_{\hat{T}\text{: kinetic}} + \underbrace{\sum_{i<j} \frac{1}{\lvert\mathbf{r}_i - \mathbf{r}_j\rvert}}_{\hat{V}_{ee}\text{: repulsion}} + \underbrace{\sum_{i} v_{\text{ext}}(\mathbf{r}_i)}_{\text{nuclei}}$$
>
> The nuclei appear only through the external potential $$v_{\text{ext}}(\mathbf{r}) = -\sum_A Z_A/\lvert\mathbf{r} - \mathbf{R}_A\rvert$$.
{: .block-definition }

For H<sub>2</sub>, the electronic wavefunction $$\Psi(\mathbf{r}_1, \mathbf{r}_2)$$ is a function of six numbers, three for each electron. The energy at given nuclear positions is

$$E(\mathbf{R}_1, \ldots, \mathbf{R}_M) = E_{\text{elec}} + \sum_{A<B} \frac{Z_A Z_B}{\lvert\mathbf{R}_A - \mathbf{R}_B\rvert}$$

This function of the nuclear coordinates is called the **potential energy surface**. Note that the second term, i.e., the repulsion between the nuclei, accounts for the steep increase in energy at small distances in the first figure. To simulate the motion of the nuclei on this surface, we need to repeatedly solve the electronic problem. In the remainder of this post, we denote the electronic Hamiltonian by $$\hat{H}$$.

### A single electron in a one-dimensional box

Before solving the electronic Schrödinger equation for H<sub>2</sub>, let us consider a simpler problem for which we can obtain an analytical solution. Suppose that a single electron is confined to a one-dimensional interval between $$x = 0$$ and $$x = L$$. Here, the two walls play the role of confining the electron, which was previously due to its attraction to the nuclei. In the absence of any potential inside the box, we only have the kinetic energy term.

$$-\frac{1}{2}\,\psi''(x) = E\,\psi(x), \qquad \psi(0) = \psi(L) = 0$$

The electron cannot be inside a wall, so the wavefunction has to reach zero at both ends.

Read the equation as $$\psi'' = -2E\,\psi$$. Where $$\psi$$ is positive it bends down, and where $$\psi$$ is negative it bends up. The curve always turns back toward zero, so it is a wave. A larger $$E$$ bends it more strongly, so the wave oscillates faster. Starting from zero at the left wall, the solution is $$\psi(x) \propto \sin(\sqrt{2E}\,x)$$.

So far, we have only used the boundary condition at the left end of the box. For which values of $$E$$ does the solution also satisfy the boundary condition at the right end?

{% include animation.liquid path="assets/img/blog/qc_box.webp" still="assets/img/blog/qc_box-still.webp" alt="Left: a satin ribbon shaped like a wave between two walls oscillates faster as its energy rises. It is kept only when it is zero at the right wall, which happens with one, two, and three half-waves. Right: the height of the wave at the right wall swings back and forth with energy and crosses zero at E1, 4E1, and 9E1." caption="Turning up the energy of an electron in a box. Left: the wave that starts at zero on the left wall. It is drawn at the height of its energy, as a ribbon only to make it easier to see. Right: the height of the wave at the right wall, for all energies tried so far. The wave is allowed only when this height is zero, which happens at \(E_1\), \(4E_1\), \(9E_1\), and so on." %}

In the left panel, we plot the candidate wavefunction $$\psi(x)$$ while varying the energy. In the right panel, we plot its value at the right boundary, $$\psi(L)$$, as a function of the energy. Each zero crossing corresponds to a solution satisfying both boundary conditions.

A wave fits only if a whole number of half-waves spans the box, $$\sqrt{2E}\,L = n\pi$$. This gives

$$E_n = \frac{n^2\pi^2}{2L^2} = n^2 E_1, \qquad n = 1, 2, 3, \ldots$$

Hence, only a discrete set of energies $$E$$ satisfies the boundary conditions. The solution with the lowest energy, i.e., the ground state, corresponds to $$n = 1$$. Note that the curve in the figure represents the wavefunction. To compute the probability of observing the electron in a given interval, we need to integrate $$\lvert\psi\rvert^2$$ over the interval. For example, the probability of finding the electron in the middle half of the box is approximately 82% in the ground state.

The ground-state energy is not zero. An electron in a box can never be fully at rest, and in a box half as wide its energy is four times larger. The effect is not small. In a box of 2 Å, about the size of our molecule, $$E_1$$ is 217 kcal/mol, twice the bond energy of H<sub>2</sub>.

### What determines the size of an atom?

An atom has no walls. What decides how large its electron cloud is? The potential terms of the equation look classical, and on their own they would pull the electron onto the nucleus. The kinetic term is where quantum mechanics enters.

To compare the two terms for clouds of different sizes, we need the energy of a wavefunction that does not necessarily solve the Schrödinger equation. If we measure the energy of such a state many times, the average is $$\langle\hat{H}\rangle = \int \Psi^*\,(\hat{H}\Psi)$$, where we integrate over all the coordinates and assume that $$\Psi$$ is normalized. For a solution, $$\hat{H}\Psi = E\Psi$$ and we recover $$E$$. For a potential $$V$$, this is simply the expectation of $$V$$ under the probability density $$\lvert\Psi\rvert^2$$. For the kinetic term of a wavefunction that vanishes far away, integration by parts gives

$$\begin{aligned} \langle \hat{T} \rangle &= -\frac{1}{2}\sum_i \int \Psi^*\,\nabla_i^2 \Psi \; d\mathbf{r}_1 \cdots d\mathbf{r}_N \\ &= \frac{1}{2}\sum_i \int \lvert\nabla_i \Psi\rvert^2 \; d\mathbf{r}_1 \cdots d\mathbf{r}_N \end{aligned}$$

In ML terms, kinetic energy is a smoothness penalty. A wavefunction that is squeezed into a small region must rise and fall steeply, so confinement costs energy. This is the $$1/L^2$$ we saw in the box.

To see how the kinetic and potential energies determine the size of an atom, let us consider a single hydrogen atom, corresponding to the limit of large separation in the first figure. We parameterize the wavefunction as $$\psi(\mathbf{r}) \propto e^{-\lVert\mathbf{r}\rVert/s}$$, where the length $$s$$ sets the size of the cloud. Since $$\lvert\nabla\psi\rvert = \lvert\psi\rvert/s$$, the kinetic energy is $$1/(2s^2)$$. The average attraction to the nucleus is $$-\langle 1/\lVert\mathbf{r}\rVert\rangle = -1/s$$. Together,

$$E(s) = \frac{1}{2s^2} - \frac{1}{s}$$

{% include animation.liquid path="assets/img/blog/qc_atom.webp" still="assets/img/blog/qc_atom-still.webp" alt="Left: a cloud of rose dots around a nucleus shrinks to a tight ball and then relaxes to a medium size. Right: the kinetic energy rises steeply as the cloud shrinks, the attraction falls, and their sum has a minimum at size one." caption="One of the two atoms of H<sub>2</sub>, squeezed. Left: its single electron, measured 900 times. Each rose dot is one result, drawn from \(|\psi|^2\). The circle has radius \(s\). Right: the energy at this size. A large cloud wastes attraction, and a small cloud costs too much kinetic energy. The total is lowest at \(s = 1\) bohr, where \(E = -\frac{1}{2}\) hartree." %}

The 900 points in the left panel correspond to 900 independent samples from the distribution of the position of a *single* electron. As we vary the parameter $$s$$ (the radius of the circle), we can compute the kinetic energy, the potential energy, and their sum, as shown in the right panel.

As we decrease the size of the orbital, the magnitude of the attractive potential energy increases as $$1/s$$. However, the kinetic energy increases as $$1/s^2$$, which explains why the electron does not collapse onto the nucleus. Setting $$E'(s) = 0$$ gives $$s = 1$$ and $$E = -\frac{1}{2}$$. In this particular example, we obtain the exact ground-state energy since our parameterization includes the ground-state wavefunction of the hydrogen atom.

This number explains the zero line of the first figure. Two separate atoms have the energy $$2 \times (-\frac{1}{2}) = -1$$ hartree. The molecule has $$-1.174$$ hartree at the bottom of the well. The difference of 0.174 hartree is the 109 kcal/mol of the bond.

### From one proton to two

The next step toward H<sub>2</sub> is a second proton, at the distance of 0.74 Å from the first. We leave the second electron out for the moment, so there is still a single electron, now with the pull of both protons in $$v_{\text{ext}}$$:

$$-\frac{1}{2}\nabla^2\psi(\mathbf{r}) + v_{\text{ext}}(\mathbf{r})\,\psi(\mathbf{r}) = E\,\psi(\mathbf{r})$$

Where is this electron? The figure shows its two lowest states, next to those of the box:

{% include animation.liquid path="assets/img/blog/qc_wells.webp" still="assets/img/blog/qc_wells-still.webp" alt="Four surfaces that sway gently while rose beads collect on them. Left column: the two lowest waves in a box, a single arch below and a wave with a hill and a valley above. Right column: the two lowest states of one electron around two protons, a hill with two peaks marked H below, and a peak and a pit marked H above. The beads gather on the hills and in the valleys and avoid the line where the wave is zero." caption="The two lowest states of one electron. The height of each surface is the wave \(\psi\), and the arrow orders the states by energy. (a) In a box. (b) Around the two protons of H<sub>2</sub> (H), in a plane through both, with energies in hartree. Each rose bead is one measurement of the electron, drawn from \(|\psi|^2\)." %}

Let us first compare the ground states in the bottom row. In both cases, the wavefunction has the same sign throughout the interior of the domain. In the molecular system, the density is concentrated near the two protons and in the region between them, where the electron is attracted to both protons.

In contrast, the wavefunctions in the top row change sign. Recall that the probability density is given by $$\lvert\psi\rvert^2$$. Hence, we can observe the electron on either side of the sign change, but the probability density vanishes where the wavefunction changes sign. In the molecular system, this corresponds to the plane halfway between the two protons.

There are also two differences. In the molecular system, the wavefunction decays gradually as we move away from the protons, whereas in the box, we imposed a zero boundary condition at a finite distance. Also, the energies in (b) are negative since we set the energy of an electron infinitely far from the protons to zero.

We will use these two states again when discussing how to assign two electrons to the orbitals of H<sub>2</sub>.

How about the second electron? If we neglect the electron-electron interaction and place both electrons in the lowest energy orbital, the total energy is $$2 \times (-1.28)$$ plus the nuclear repulsion of $$0.71$$, i.e., $$-1.85$$ hartree. However, the ground-state energy of H<sub>2</sub> is approximately $$-1.17$$ hartree. The error of 0.68 hartree is about four times the bond energy itself.

### Energy as a loss function

Due to the electron-electron interaction, we can no longer solve two independent single-electron problems. How can we approximate the ground-state energy in this case? Recall that for the hydrogen atom, we parameterized the wavefunction and minimized the energy with respect to its parameter. The following result justifies this approach for a general system.

> **Variational principle.** For any normalized trial wavefunction $$\tilde{\Psi}$$ that is allowed for the electrons,
>
> $$\langle\tilde{\Psi}\mid\hat{H}\mid\tilde{\Psi}\rangle = \int \tilde{\Psi}^*\,\hat{H}\,\tilde{\Psi}\;d\mathbf{r}_1 \cdots d\mathbf{r}_N \;\geq\; E_0$$
>
> with equality exactly when $$\tilde{\Psi}$$ is a ground state.
{: .block-lemma }

The reason is short. Expand $$\tilde{\Psi} = \sum_k c_k \Psi_k$$ in the eigenstates of $$\hat{H}$$. Then the energy is $$\sum_k \lvert c_k\rvert^2 E_k$$, a weighted average of energies that are all at least $$E_0$$.

If you are familiar with ML, you can think of the parameterized wavefunction as a model and its energy as a loss function. The variational principle guarantees that decreasing this loss brings the estimated energy closer to the ground-state energy. In quantum chemistry, the family of wavefunctions we consider is called an **ansatz**. How should we parameterize the wavefunction?

### Representing the wavefunction on a grid

A straightforward approach is to discretize the wavefunction on a grid. With 100 grid points per dimension, we need $$100^3 = 10^6$$ values for a single electron. For H<sub>2</sub>, we already need $$10^{12}$$ values, and for a single water molecule with ten electrons, we need $$10^{60}$$ values. In general, the number of parameters is $$G^{3N}$$ for $$G$$ points per dimension.

This brings us back to the two approaches mentioned in the introduction. We can either exploit the structure of $$\Psi$$ to parameterize it efficiently or reformulate the problem in terms of the three-dimensional electron density. Let us first consider the former approach.

## Hartree-Fock: One Orbital at a Time

### Independent electrons

The simplest structure is a product. Give each electron its own function of three coordinates, called an **orbital**:

$$\Psi(\mathbf{r}_1, \ldots, \mathbf{r}_N) = \phi_1(\mathbf{r}_1)\,\phi_2(\mathbf{r}_2) \cdots \phi_N(\mathbf{r}_N)$$

This is the Hartree product. The joint probability $$\lvert\Psi\rvert^2$$ factorizes as well, so the electrons are statistically independent. It is a mean-field model in the same sense as in variational inference. Instead of one function in $$3N$$ dimensions we need $$N$$ functions in three dimensions. The price is that each electron can only respond to the average of the others and not to where they are at this moment. We will come back to this price.

### Antisymmetry and spin

There is one issue with the above parameterization. To explain this, we first need to introduce the **spin** of an electron. Measuring the spin along a given axis gives one of two possible outcomes, which we denote by up and down. Let $$\mathbf{x} = (\mathbf{r}, \sigma)$$ denote the position and spin of an electron. Recall that electrons are indistinguishable. Exchanging two of them cannot change the probability $$\lvert\Psi\rvert^2$$, so $$\Psi$$ either stays the same or changes its sign. Both cases exist in nature, and particles of the second kind are called *fermions*. Experiments tell us that electrons are fermions. Hence, in addition to solving the Schrödinger equation, the wavefunction should be antisymmetric with respect to the exchange of any pair of electrons, i.e.,

$$\Psi(\ldots, \mathbf{x}_i, \ldots, \mathbf{x}_j, \ldots) = -\Psi(\ldots, \mathbf{x}_j, \ldots, \mathbf{x}_i, \ldots)$$

If two electrons had the same position and spin, the swap would change nothing, so $$\Psi = -\Psi = 0$$. In other words, the probability density vanishes wherever two electrons with the same spin meet. The above product does not satisfy this rule. A determinant builds it in, because swapping two rows flips its sign:

> **Slater determinant.** Let $$\psi_1, \ldots, \psi_N$$ be orthonormal spin orbitals, each a spatial orbital times a spin state. Then
>
> $$\Psi(\mathbf{x}_1, \ldots, \mathbf{x}_N) = \frac{1}{\sqrt{N!}} \begin{vmatrix} \psi_1(\mathbf{x}_1) & \cdots & \psi_N(\mathbf{x}_1) \\ \vdots & \ddots & \vdots \\ \psi_1(\mathbf{x}_N) & \cdots & \psi_N(\mathbf{x}_N) \end{vmatrix}$$
{: .block-definition }

If two columns are equal, the determinant is zero. This is the **Pauli exclusion principle**: each spin orbital holds at most one electron, so each spatial orbital holds at most two, one for each spin.

The box is a good place to see this, because the wavefunction of two electrons on a line can be drawn in full. For H<sub>2</sub> we would need six axes, three for each electron. In the box we need only two. Let $$\phi_1$$ and $$\phi_2$$ be the two lowest states of the box, the purple and the teal ribbon from before. They stand in for the purple and the teal state of H<sub>2</sub>. Ignore the repulsion for now.

The wavefunction $$\Psi(x_1, x_2)$$ is a surface over a square. A point of the square is not a place in the box. It says where both electrons are at once: $$x_1$$ is the position of electron 1, and $$x_2$$ is the position of electron 2. On the diagonal $$x_1 = x_2$$ they are at the same place.

The product $$\phi_1(x_1)\,\phi_2(x_2)$$ is not antisymmetric. For two electrons with the same spin, the determinant subtracts the copy with the electrons swapped:

$$\Psi(x_1, x_2) = \frac{\phi_1(x_1)\,\phi_2(x_2) - \phi_2(x_1)\,\phi_1(x_2)}{\sqrt{2}}$$

{% include animation.liquid path="assets/img/blog/qc_two.webp" still="assets/img/blog/qc_two-still.webp" alt="A colored surface over a square with axes x1 and x2. It starts with a rose hill and a blue valley cut across the diagonal. As the swapped copy is subtracted, the hill and the valley move to opposite sides of the diagonal, and the surface along the diagonal becomes flat at zero." caption="Two electrons with the same spin in a box. Each point of the square is one arrangement of both electrons. The height is \(\Psi(x_1, x_2)\), positive in rose and negative in blue. The surface starts as the product of the two lowest states. Subtracting the swapped copy pulls it to zero along the dark line, where both electrons would be at the same place." %}

At the start, the dark line runs over the hill, so it is quite likely to find the two electrons close to each other. At the end it lies flat at zero. What remains is a hill and a valley on opposite sides of the line. On the hill, electron 1 is farther to the right than electron 2. In the valley they have traded places, and the sign is flipped. The probability that the two electrons are within a tenth of the box length of each other drops from 20% to 1.6%. The two electrons can still be in the same half of the box, but the probability of this drops from 50% to 14%. They avoid each other even though nothing in the equation pushes them apart.

How does this constraint affect the energy? In the absence of interactions, two electrons with opposite spins can occupy the same ground-state orbital, giving a total energy of $$2E_1$$. For two electrons with the same spin, the lowest energy we can obtain is $$E_1 + 4E_1 = 5E_1$$ since we need to occupy two different orbitals. We can make a similar comparison for H<sub>2</sub>.

{% include figure.liquid loading="lazy" path="assets/img/blog/qc_filling.svg" class="img-fluid" zoomable=true alt="Two panels, each with the purple lowest state below and the teal second state above. Left: two rose arrows, one up and one down, sit on the purple level. The energy is minus 1.85 hartree without repulsion and minus 1.17 with it. Right: one up arrow sits on the purple level and one up arrow on the teal level. The energy is minus 1.18 hartree without repulsion and minus 0.78 with it." caption="Where the two electrons of H<sub>2</sub> go. Each rose arrow is one electron, and its direction is the spin. (a) With opposite spins, both fit into the lowest state. (b) With the same spin, one electron has to take the second state. Below: the energy of the molecule at 0.74 Å. The first line is for the electrons as drawn, which do not repel each other. The second line comes from a separate exact calculation with the repulsion, for which the arrows are only an approximate picture." %}

Let us first ignore the repulsion between the electrons, as in the box. With opposite spins, both electrons take the purple state, which gives the $$-1.85$$ hartree we computed earlier. With the same spin, the second electron has to take the teal state, which vanishes halfway between the protons. The energy is then only $$-1.18$$ hartree.

The repulsion raises both energies. It also makes the two electrons depend on each other, so the exact wavefunction is no longer given by two arrows on two levels. However, the order of the two energies remains the same. Recall that two separate atoms have $$-1$$ hartree. With opposite spins, the exact energy of $$-1.17$$ is lower, and we get a bond. With the same spin, the exact energy of $$-0.78$$ is higher, and the atoms push each other away.

In the restricted Hartree-Fock approximation for the ground state of H<sub>2</sub>, the two electrons have opposite spins and occupy the same spatial orbital $$\phi$$. In this case, the determinant factorizes as follows.

$$\Psi = \phi(\mathbf{r}_1)\,\phi(\mathbf{r}_2) \times \frac{\uparrow\downarrow - \downarrow\uparrow}{\sqrt{2}}$$

The spin part carries the minus sign, and the positions are still independent.

We can check this in H<sub>2</sub> itself. The full wavefunction has six dimensions, so we look at one slice. Put electron 1 at a fixed place and ask where electron 2 is. In the box, this would mean fixing $$x_1$$ and walking across the surface along $$x_2$$. We stretch the bond to 1.6 Å, about twice its normal length, because the effect is then easier to see:

{% include animation.liquid path="assets/img/blog/qc_pair.webp" still="assets/img/blog/qc_pair-still.webp" alt="Three disks with two hydrogen atoms marked H and a rose bead that circles around them. The purple surface has peaks at the atoms. Left: two equal peaks that never change. Middle: a single tall peak that is always on the atom away from the bead. Right: two peaks, with the one away from the bead larger." caption="Where is electron 2 of H<sub>2</sub>, given electron 1? The disk is a plane through both protons (H). The rose bead is electron 1, which we place by hand. The height is the probability density of electron 2. Left: in the mean-field state, electron 2 ignores the bead. Middle: with equal spins, the determinant alone keeps them apart. Right: in the exact ground state, electrons with opposite spins also avoid each other, because they repel." %}

Each peak corresponds to the position of a proton. We are interested in how the relative heights of the two peaks change as we vary the position of the first electron.

For the product of two spatial orbitals in the left panel, the conditional density of the second electron is independent of the position of the first electron. By symmetry, the probability that the two electrons are on the same side of the molecule is 50%.

In the middle panel, we consider two electrons with the same spin. Even in the absence of electron-electron repulsion, the antisymmetry constraint makes it less likely to observe the two electrons close to each other.[^triplet] This is analogous to the two electrons in the box. The probability of observing both electrons on the same side is now only 7%.

Finally, the right panel shows the ground state of the stretched molecule. Although the electrons have opposite spins, their positions are correlated due to the electron-electron repulsion. In this case, the probability of observing both electrons on the same side is 25%.

### The best single determinant

**Hartree-Fock theory** minimizes the energy over all single determinants. For molecules like H<sub>2</sub> or water, in which every orbital holds a pair of electrons, we can minimize with respect to each orbital while keeping the orbitals orthonormal. Recall that minimizing $$x^\top A x$$ subject to $$\lVert x\rVert = 1$$ gives the eigenvalue equation $$Ax = \lambda x$$. In the same way, we obtain an eigenvalue equation for one electron at a time:

> **Hartree-Fock equations.** With $$N/2$$ orbitals that hold two electrons each, and the density $$\rho(\mathbf{r}) = 2\sum_{j=1}^{N/2} \lvert\phi_j(\mathbf{r})\rvert^2$$,
>
> $$\Bigl[-\frac{1}{2}\nabla^2 + v_{\text{ext}}(\mathbf{r}) + v_{\text{H}}(\mathbf{r}) - \hat{K}\Bigr]\phi_i(\mathbf{r}) = \varepsilon_i\,\phi_i(\mathbf{r})$$
>
> $$v_{\text{H}}(\mathbf{r}) = \int \frac{\rho(\mathbf{r}')}{\lvert\mathbf{r} - \mathbf{r}'\rvert}\,d\mathbf{r}'$$
>
> $$(\hat{K}\phi_i)(\mathbf{r}) = \sum_{j=1}^{N/2} \phi_j(\mathbf{r}) \int \frac{\phi_j^*(\mathbf{r}')\,\phi_i(\mathbf{r}')}{\lvert\mathbf{r} - \mathbf{r}'\rvert}\,d\mathbf{r}'$$
{: .block-definition }

The eigenvalue $$\varepsilon_i$$ is called the **orbital energy**. It is the energy of one electron in the potential of the nuclei and the average field of the others. The first two terms in the brackets are the same as for a single electron, so the electron-electron repulsion should be contained in the last two.

The **Hartree potential** $$v_{\text{H}}$$ is the electrostatic repulsion from the average cloud of all electrons. That cloud includes the electron we are looking at, which should not repel itself. The **exchange operator** $$\hat{K}$$ repairs this.

We did not add this operator by hand. Recall that for two electrons with the same spin, the determinant is a product minus its swapped copy. When we square it to compute the average repulsion, each product multiplied by itself gives the repulsion between two clouds, which leads to $$v_{\text{H}}$$. The product multiplied by its swapped copy gives a term with a minus sign, in which the two orbitals have traded places. This is the origin of $$\hat{K}$$ and its name. In H<sub>2</sub> there is only one orbital, and the two terms are easy to compare:

$$v_{\text{H}}\,\phi - \hat{K}\phi = (2 - 1)\,\phi(\mathbf{r}) \int \frac{\lvert\phi(\mathbf{r}')\rvert^2}{\lvert\mathbf{r} - \mathbf{r}'\rvert}\,d\mathbf{r}'$$

Each electron feels exactly one other electron. In larger molecules $$\hat{K}$$ also contains terms with $$j \neq i$$, which lower the energy because electrons with the same spin already keep apart. Exchange is nonlocal: its value at $$\mathbf{r}$$ depends on $$\phi_i$$ everywhere, not just at $$\mathbf{r}$$.

The operator in the brackets depends on the orbitals that it determines. We guess the orbitals, build the operator, solve for new orbitals, and repeat until they stop changing. This is the **self-consistent field** (SCF) procedure. DFT uses the same loop, so we will watch it run there.

### What is missing

At the bond length of H<sub>2</sub>, Hartree-Fock recovers 97% of the total energy. That sounds good until we compare it with the quantity that chemists need. Only a small part of the total energy belongs to the bond. The exact bond energy is 109 kcal/mol, and Hartree-Fock gives 84.

The difference between the exact energy and the Hartree-Fock energy is called the **correlation energy**:

$$E_{\text{corr}} = E_{\text{exact}} - E_{\text{HF}} \leq 0$$

It is negative because of the variational principle, and it is about $$-25$$ kcal/mol here. It comes from the avoidance in the right panel of the last figure, which a single determinant cannot express.

The limitation of using a single determinant becomes more apparent when we increase the distance between the two atoms. At a sufficiently large distance, the shared orbital is approximately an equal combination of the two atomic orbitals, $$\phi = (L + R)/\sqrt{2}$$. Substituting this expression into the product, we obtain

$$\begin{aligned} \phi(\mathbf{r}_1)\,\phi(\mathbf{r}_2) = \; & \frac{1}{2}\bigl[\underbrace{L(\mathbf{r}_1)R(\mathbf{r}_2) + R(\mathbf{r}_1)L(\mathbf{r}_2)}_{\text{one electron on each atom}}\bigr] \\ + \; & \frac{1}{2}\bigl[\underbrace{L(\mathbf{r}_1)L(\mathbf{r}_2) + R(\mathbf{r}_1)R(\mathbf{r}_2)}_{\text{both on the same atom}}\bigr] \end{aligned}$$

Even in the limit of infinite separation, this approximation assigns a probability of 1/2 to the configurations in which both electrons occupy the same atom, i.e., H<sup>+</sup> and H<sup>−</sup>. This is costly. The energy of H<sup>+</sup> and H<sup>−</sup> together is about $$-0.53$$ hartree, compared to $$-1$$ hartree for two neutral atoms. In contrast, the exact ground state in this limit only contains the first term, which assigns one electron to each atom. Representing this term requires a sum of two products.

More accurate wavefunction methods therefore combine many determinants. Configuration interaction, coupled cluster, and perturbation theory (MP2) differ in how they choose the combination. The widely trusted CCSD(T) costs $$O(N^7)$$, so doubling the molecule makes it 128 times more expensive. <span id="cite-szabo1996"></span>[Szabo & Ostlund (1996)](#ref-szabo1996) is the standard textbook for this route.

## Density Functional Theory

As we increase the number of determinants, the computational cost of representing the wavefunction increases rapidly. Can we avoid modeling the wavefunction altogether? Recall that the quantity visualized in the first figure was the electron density, which we can obtain by marginalizing out all but one electron and multiplying by the number of electrons.

> **Electron density.** The expected number of electrons per unit volume at $$\mathbf{r}$$ is
>
> $$\rho(\mathbf{r}) = N \int \lvert\Psi(\mathbf{r}, \mathbf{r}_2, \ldots, \mathbf{r}_N)\rvert^2\;d\mathbf{r}_2 \cdots d\mathbf{r}_N$$
>
> (with a sum over all spins). It is nonnegative and integrates to $$N$$.
{: .block-definition }

The density is a function in three dimensions, no matter how many electrons there are. The glass surfaces in the first animation show it for H<sub>2</sub>. On the grid above it needs $$10^6$$ numbers for hydrogen and also for water.

In general, we cannot recover a joint distribution from its marginals. For example, we just saw that two wavefunctions can describe very different correlations between the electrons. Why would the marginal density be sufficient to compute the ground-state energy?

### Searching in two steps

Look at which parts of the energy need the full wavefunction. The pull of the nuclei does not. All electrons are alike, so

$$\begin{aligned} \Bigl\langle \sum_i v_{\text{ext}}(\mathbf{r}_i) \Bigr\rangle &= N \int v_{\text{ext}}(\mathbf{r}_1)\,\lvert\Psi\rvert^2\,d\mathbf{r}_1 \cdots d\mathbf{r}_N \\ &= \int \rho(\mathbf{r})\,v_{\text{ext}}(\mathbf{r})\,d\mathbf{r} \end{aligned}$$

Only the marginal enters. The kinetic energy and the repulsion do depend on $$\Psi$$. Now organize the search for the ground state in two steps. First, among all wavefunctions with the same density $$\rho$$, find the one with the lowest $$\hat{T} + \hat{V}_{ee}$$. Then compare the winners:

$$\begin{aligned} E_0 &= \min_{\Psi}\,\langle\Psi\mid\hat{H}\mid\Psi\rangle \\ &= \min_{\rho}\Bigl\{\underbrace{\min_{\Psi \to \rho}\,\langle\Psi\mid\hat{T} + \hat{V}_{ee}\mid\Psi\rangle}_{F[\rho]} + \int \rho(\mathbf{r})\,v_{\text{ext}}(\mathbf{r})\,d\mathbf{r}\Bigr\} \end{aligned}$$

Here $$\Psi \to \rho$$ means that $$\Psi$$ has the density $$\rho$$. Nothing was approximated. We grouped the candidates by their density and minimized within each group before comparing groups. This argument is due to <span id="cite-levy1979"></span>[Levy (1979)](#ref-levy1979).

We cannot draw all wavefunctions of H<sub>2</sub>, but we can draw them all for a toy version. Keep the two atoms and the two electrons, and allow each electron only two places: on the left atom or on the right atom. The density is then a single number, the split of the two electrons between the atoms. It can be anything from 2 : 0 (both on the left) over 1 : 1 to 0 : 2.

How many numbers describe a wavefunction in this case? We again consider two electrons with opposite spins, for which the spin part carries the minus sign. The spatial part should then stay the same when we exchange the electrons, so "1 left, 2 right" and "1 right, 2 left" share a single amplitude. This leaves three amplitudes: $$a$$ for both electrons on the left, $$b$$ for both on the right, and $$c$$ for one on each. Their squares sum to one, so **every such wavefunction is a point on a sphere**. (Opposite points differ only by an overall sign and describe the same state, so the front half is enough.)

The density follows from these probabilities. The expected number of electrons on the left atom is $$2a^2 + c^2$$, and the number on the right atom is $$2b^2 + c^2$$. We also need the energy without the pull of the nuclei. In suitable units, it is

$$\langle\hat{T} + \hat{V}_{ee}\rangle = a^2 + b^2 - \sqrt{2}\,c\,(a + b)$$

The first two terms are the repulsion, which we only pay when both electrons are on the same atom. The last term is the kinetic energy. It is low when $$c$$ has the same sign as $$a$$ and $$b$$, and high when the signs differ. This is the smoothness penalty again.

{% include animation.liquid path="assets/img/blog/qc_search.webp" still="assets/img/blog/qc_search-still.webp" alt="Left: a sphere colored from purple at low energy to amber at high energy, with thin lines of equal density, and below it two atoms with clouds whose sizes show the electrons on each. A rose bead slides along one line to its lowest point, and the lowest points of all lines form a teal path. Right: the energies of these points trace a bowl-shaped curve from 2 to 0 over 1 to 1 to 0 to 2, which is then tilted so that its minimum moves to the right." caption="The two-step search in a toy H<sub>2</sub>. Left: every point of the sphere is a wavefunction. Color shows \(\langle\hat{T}+\hat{V}_{ee}\rangle\), low in purple and high in amber. The rose bead is one of them, a joint state of both electrons. All wavefunctions on the dark line, including its second branch below, have the same density, and the two disks under the sphere show this density as electrons on each atom. Right: the energy against the density. The gray bar is the range of energies along the dark line. The best wavefunction for each density (teal) gives the curve \(F[\rho]\)." %}

The movie has three parts:

First, the density is fixed at 1.85 electrons on the left atom and 0.15 on the right. Many wavefunctions have this density, namely all those on the dark line. The bead slides to the one with the lowest energy. This is the inner minimization, and on the right it gives one point of $$F[\rho]$$.

Then this is repeated for every other density. The best wavefunctions form the teal path on the sphere, and their energies form the teal curve $$F[\rho]$$. The outer minimization only has to find the lowest point of this curve. It is at 1 : 1, one electron per atom *on average*. This is the answer for H<sub>2</sub>, whose two protons pull equally hard. Note that the density does not tell us whether the electrons are on different atoms. The state $$(a, b, c) = (0, 0, 1)$$, where they always are, and the state $$(1/\sqrt{2}, 1/\sqrt{2}, 0)$$, where they never are, both have the density 1 : 1. The best wavefunction lies in between. Its electrons share an atom with probability 28%.

At the end we make the right nucleus pull harder, as in HeH<sup>+</sup>, a molecule that also has two electrons. The pull adds a straight tilt to the curve, and the minimum moves toward the right atom. The curve $$F$$ itself does not change.

Note that $$F$$ is independent of the external potential $$v_{\text{ext}}$$. Hence, we can reuse the same functional even when we change the nuclear charges or positions. For the original H<sub>2</sub> problem, we would need to optimize over an infinite-dimensional space of wavefunctions for each three-dimensional density function, but the argument is identical.

> **Foundations of DFT** (<span id="cite-hohenberg1964"></span>[Hohenberg & Kohn, 1964](#ref-hohenberg1964); [Levy, 1979](#ref-levy1979)).
>
> 1. There is a universal functional $$F[\rho]$$, the same for every system of electrons, such that the ground-state energy is $$E_0 = \min_\rho \bigl\{F[\rho] + \int \rho\,v_{\text{ext}}\,d\mathbf{r}\bigr\}$$. The minimum is over densities that come from some wavefunction of $$N$$ electrons.
> 2. The ground-state density determines $$v_{\text{ext}}$$ up to a constant. It therefore determines $$\hat{H}$$, and in principle every property of the system.
{: .block-lemma }

The two-step search proves the first statement. The second needs one more argument, given in the appendix.

Have we actually simplified the problem? Computing $$F[\rho]$$ by definition still requires optimizing over the wavefunctions consistent with a given density. The practical advantage of DFT depends on how accurately and efficiently we can approximate $$F$$.

### Kohn-Sham density functional theory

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

How do we find the orbitals? Compare two minimization problems. For the real electrons, suppose that we are at the minimum and move a small amount of density from one point to another, keeping the number of electrons fixed. If the derivative of the energy with respect to the density were smaller at the second point, this would lower the energy. Hence, at the minimum, the derivative should have the same value everywhere:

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

For H<sub>2</sub> there is one orbital with two electrons. This is the problem of one electron around two protons again, with a corrected potential. The correction stands for the other electron:

{% include figure.liquid loading="lazy" path="assets/img/blog/qc_potential.svg" class="img-fluid" zoomable=true alt="Left: along the bond, the potential of the nuclei has two deep wells, the repulsion from the density is a broad positive hill, and the exchange-correlation potential is a shallow negative dip. Right: their sum has two narrower wells, and the density sits on a horizontal line at the orbital energy." caption="The potential that an electron feels in Kohn-Sham H<sub>2</sub>, along the line through both protons (H). (a) The three parts of \(v_{\text{KS}}\). (b) Their sum (purple), next to the bare pull of the protons (faint blue). The rose line is the energy \(\varepsilon_1\) of the occupied orbital, and the shape on top is the density of the two electrons (not to scale)." %}

Read the plot as a walk along the bond. The height is the potential energy of one electron placed at that point. It is the same for both electrons, because they share one orbital and differ only in spin. The blue curve in (a) is the pull of the protons. If it were the only one, we would be back at the single electron from before, with its purple and teal states. The amber curve is the push from the electron cloud, which is strongest in the middle of the molecule. The cloud contains both electrons, so it also includes the push of an electron on itself. The teal curve takes this part away again, together with the other corrections.

At the midpoint of the bond the three values are $$-2.86$$, $$+1.93$$, and $$-0.70$$ hartree. Their sum is $$-1.63$$, which is the top of the small purple bump in (b). The wells are still at the protons, but they are narrower than without the second electron. The orbital energy therefore rises from $$-1.28$$ to $$-0.38$$ hartree. The density in rose has its peaks at the two protons, where the potential is lowest.

The resulting equation is similar to the Hartree-Fock equation, with $$-\hat{K}$$ replaced by $$v_{\text{xc}}$$. However, the approximations we make in the two methods are quite different. In Hartree-Fock, we restrict the family of wavefunctions to Slater determinants and evaluate the energy using the original Hamiltonian. In Kohn-Sham DFT, we would obtain the exact ground-state energy and density if we knew $$E_{\text{xc}}$$. In practice, we approximate this functional, in which case the resulting energy can also be lower than the true ground-state energy.

Since the equations look so similar, it is tempting to interpret the Kohn-Sham orbitals as in Hartree-Fock. However, they belong to the imaginary electrons, so their determinant is not the wavefunction of the molecule. And the energies $$\varepsilon_i$$ do not add up to the total energy, because $$v_{\text{H}}$$ counts the repulsion of each pair twice. The appendix has the correct sum.

### Approximating the remainder

All the difficulty now sits in $$E_{\text{xc}}[\rho]$$. The first approximation is the **local density approximation** (LDA). Consider an imaginary system, the uniform electron gas, whose density is the same everywhere. It is described by a single number, so its exchange-correlation energy per electron, $$\epsilon_{\text{xc}}(\rho)$$, can be computed accurately once and tabulated. At each point of the molecule, we look up this value for the local density and multiply it by the density:

$$E_{\text{xc}}^{\text{LDA}}[\rho] = \int \rho(\mathbf{r})\;\epsilon_{\text{xc}}\bigl(\rho(\mathbf{r})\bigr)\,d\mathbf{r}$$

We can view this approximation as applying the same function to the density at each point and integrating the outputs. A natural extension is to include additional features of the density as inputs. For example, the generalized gradient approximation (GGA) also uses the gradient $$\nabla\rho$$, and PBE is the best-known example. Meta-GGA functionals such as SCAN add the local kinetic energy of the orbitals. Hybrid functionals such as B3LYP mix in some of the exchange $$\hat{K}$$ from Hartree-Fock. <span id="cite-perdew2001"></span>[Perdew & Schmidt (2001)](#ref-perdew2001) call this sequence Jacob's Ladder.

In practice, these functionals also take the densities of the spin-up and spin-down electrons as two separate inputs, since only electrons with the same spin are kept apart by antisymmetry. We omit this from the notation, but it will matter in the example below.

Higher rungs use richer inputs and usually cost more, but they are not guaranteed to be more accurate for a given molecule. Choosing a functional is similar to choosing an inductive bias.

### The same molecule, three answers

Now we can return to the first figure. We repeat the same experiment with each method: hold the two protons at a distance $$R$$, solve for the electrons, and write down the energy. The purple curve is the one from the introduction:

{% include figure.liquid loading="lazy" path="assets/img/blog/qc_curves.svg" class="img-fluid" zoomable=true alt="Left: energy curves of the hydrogen molecule from 0.4 to 4 angstrom. All have a well near 0.74 angstrom. At large distance the exact curve goes to zero, PBE ends near 48, and Hartree-Fock ends near 131 kcal/mol. Right: near the minimum, PBE lies close to the exact curve and Hartree-Fock lies well above." caption="The energy of H<sub>2</sub> relative to two separate atoms, each computed with the same method. (a) Near the minimum all curves have the right shape. When the bond is stretched, both approximations fail to reach zero. (b) The depths are 109 (exact), 105 (PBE), and 84 kcal/mol (Hartree-Fock)." %}

Consider the region near the minimum in panel (b). All three methods predict similar equilibrium bond lengths. However, the errors in the bond energy are approximately 4 kcal/mol for PBE and 25 kcal/mol for Hartree-Fock. The fact that we can obtain a significantly more accurate estimate at a comparable computational cost in this example illustrates the appeal of DFT.

What happens when we stretch the bond? At 4 Å, the energy relative to two isolated hydrogen atoms should be close to zero. In panel (a), both Hartree-Fock and PBE significantly overestimate this energy. We have already seen why restricted Hartree-Fock fails in this case. It assigns half of the probability to configurations where both electrons occupy the same atom.

The failure of PBE is more subtle. The density of the stretched molecule is close to the sum of the densities of two neutral atoms, so why is the energy not the sum of their energies? The answer lies in the spin. An isolated hydrogen atom has one electron, whose spin is, e.g., up. In our calculation, the two electrons with opposite spins share a single orbital, so each atom carries half of a spin-up electron and half of a spin-down electron.

PBE only sees these two densities near each point. It does not know that whenever one electron is at this atom, the other is at the other atom. As a result, it assigns a higher energy to the two halves than to a single electron. The difference is 26 kcal/mol for each atom, i.e., 52 kcal/mol for both, and this is what the PBE curve approaches as we stretch the bond further. The exact functional would assign the same energy to both cases. This is a well-studied problem in the context of bond breaking (<span id="cite-cohen2008"></span>[Cohen et al., 2008](#ref-cohen2008)).[^unrestricted]

This distinction is relevant when training ML models on DFT calculations. Even if we have infinitely many training examples and perfectly reproduce the DFT energy (teal), we would still have the error due to the choice of the functional relative to the reference energy (purple).

## Implementing Kohn-Sham DFT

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

For H<sub>2</sub> this is small enough to print. We use four functions, a narrow and a wide one on each atom:

{% include figure.liquid loading="lazy" path="assets/img/blog/qc_matrices.svg" class="img-fluid" zoomable=true alt="Left: a narrow and a wide bell-shaped function on each hydrogen atom add up to an orbital with two peaks. Right: heat maps with numbers for the four-by-four matrices F and S and the coefficient column C, arranged as an equation with orbital energy minus 0.38." caption="H<sub>2</sub> in a basis of four functions (6-31G). (a) Teal functions sit on the left atom and amber ones on the right, narrow (solid) and wide (dashed). Scaled by their coefficients, they add up to the occupied orbital (purple). (b) The matrix equation for this orbital, with the actual numbers. The line next to each row shows which function it belongs to." %}

Panel (a) is the sum $$\phi = \sum_\mu C_\mu \chi_\mu$$. The result is again the single hill with peaks at both protons. The four coefficients are the column $$\mathbf{C}$$ in panel (b): 0.33 for each narrow function and 0.27 for each wide one. They are the same for both atoms because the molecule is symmetric.

The entries of $$\mathbf{S}$$ measure how much two functions overlap. The narrow and the wide function on the same atom overlap by 0.66, and the two narrow functions on different atoms by 0.45. The entries of $$\mathbf{F}$$ measure the energy between two functions. We can check the first row by hand. With the rounded numbers in the figure, the left side gives $$-0.304$$. The right side gives $$0.794 \times (-0.38) = -0.302$$, and the small difference is due to rounding. The number $$-0.38$$ is the orbital energy $$\varepsilon_1$$, which we saw as the rose line of the potential figure.

The matrix $$\mathbf{F}$$ is called the **Fock matrix**, or the Hamiltonian matrix in the ML literature. To obtain the density, we need the occupied orbitals. Note that the equation contains $$\mathbf{S}$$ because the functions $$\chi_\mu$$ overlap, so it is a *generalized* eigenvalue problem. Its solutions with the $$N/2$$ lowest $$\varepsilon_i$$ form the columns of the occupied block $$\mathbf{C}_{\text{occ}} \in \mathbb{R}^{K \times N/2}$$, normalized such that $$\mathbf{C}_{\text{occ}}^\top\mathbf{S}\,\mathbf{C}_{\text{occ}} = \mathbf{I}$$. They define the **density matrix** and the density:

$$\mathbf{P} = 2\,\mathbf{C}_{\text{occ}}\mathbf{C}_{\text{occ}}^\top, \qquad \rho(\mathbf{r}) = \sum_{\mu\nu} P_{\mu\nu}\,\chi_\mu(\mathbf{r})\,\chi_\nu(\mathbf{r})$$

Solving the matrix equation costs $$O(K^3)$$, and $$K$$ grows in proportion to the number of atoms. Compare this with $$G^{3N}$$.

### The self-consistent field loop

Note that the matrix $$\mathbf{F}$$ depends on the electron density through $$v_{\text{H}}$$ and $$v_{\text{xc}}$$. On the other hand, we need the solutions of the eigenvalue problem for $$\mathbf{F}$$ to compute the electron density. This naturally leads to a fixed-point iteration, called the **self-consistent field (SCF) method**. Given an initial density, we construct $$\mathbf{F}$$, solve the generalized eigenvalue problem, and compute a new density from the occupied orbitals.

$$\mathbf{P} \;\longrightarrow\; \mathbf{F}(\mathbf{P}) \;\longrightarrow\; \mathbf{C}_{\text{occ}} \;\longrightarrow\; \text{new } \mathbf{P}$$

We need a density to start from. For H<sub>2</sub>, take the state of one electron around the two protons, the purple one from the beginning, and put both electrons into it as if they did not repel. Then let the loop correct it:

{% include animation.liquid path="assets/img/blog/qc_scf.webp" still="assets/img/blog/qc_scf-still.webp" alt="Left: a surface with two peaks over the plane of the molecule. It starts tall and rose, drops and turns blue, rises again in pale rose, and settles in lavender. Right: the number of misplaced electrons falls in a straight line on a logarithmic scale." caption="The SCF loop for H<sub>2</sub> with PBE. Left: the electron density in a plane through both protons (H). Height is the density, and color compares it with the final answer: rose is too much, blue is too little. Right: how many of the two electrons are in the wrong place, \(\frac{1}{2}\int|\rho-\rho_{\text{final}}|\,d\mathbf{r}\). The motion between iterations is interpolated." %}

The two peaks are the electron cloud at the two protons, the same cloud that the glass surfaces showed in the first animation. At iteration 0 everything near the protons is rose. The start ignores the repulsion, so the cloud is too tight, and about 0.26 of the 2 electrons are in the wrong place. After one step the peaks are blue: now there is too little density. After six steps the color is gone, and less than 0.001 electrons are misplaced.

Why does the density oscillate? When the initial density is too concentrated, the repulsive potential is large, resulting in a more diffuse density at the next iteration. This, in turn, reduces the repulsion and leads to a more concentrated density. For H<sub>2</sub>, the magnitude of the oscillation decreases by approximately a factor of three at each iteration.

For more complicated molecules, the magnitude of the oscillations can increase over iterations. A simple approach is **damping**, where we update the density by interpolating between the previous and the newly computed densities. This is analogous to decreasing the learning rate in optimization. In practice, one can also extrapolate using the densities from several previous iterations. Even then, convergence is not guaranteed, and different initializations may converge to solutions with different energies.

This loop runs again for every new arrangement of the atoms, so a molecular dynamics trajectory can require millions of them.

## Applications of Deep Learning

So far, we have discussed how to compute the energy of a molecule given its atomic coordinates. At which step of this computation can we use deep learning?

**The wavefunction.** FermiNet (<span id="cite-pfau2020"></span>[Pfau et al., 2020](#ref-pfau2020)) is a richer ansatz. It keeps the determinant for antisymmetry, but each orbital may depend on the positions of all electrons, so the electrons can avoid each other. The energy is the loss, as in our hydrogen example, and no training data is needed. The price is a new optimization for every molecule, unless the network is built to share across molecules.

**The functional.** The remainder $$E_{\text{xc}}[\rho]$$ is an unknown function with known inputs. It can be learned from accurate wavefunction calculations and then used in the ordinary SCF loop.

**The converged solution.** The SCF loop maps atoms to a fixed point, and a network can learn this map directly. GPWNO, from our group (<span id="cite-kim2024"></span>[Kim & Ahn, 2024](#ref-kim2024)), predicts the density $$\rho(\mathbf{r})$$. QHFlow, also from our group (<span id="cite-kim2025"></span>[Kim et al., 2025](#ref-kim2025)), predicts the matrix $$\mathbf{F}$$ with equivariant flow matching. From a good $$\mathbf{F}$$, a single eigenvalue problem gives the orbitals and the density. The matrix also changes in a known way when the molecule rotates, which is why these models use the tools from the post on <a href="/blog/2026/spherical-equivariant-layers/">spherical equivariant layers</a>.

**The surface.** A machine-learning force field skips the electrons and predicts $$E(\mathbf{R}_1, \ldots, \mathbf{R}_M)$$ and its slopes. It is the fastest option, and it returns the least information.

The distinction between the first two and the last two approaches is worth mentioning. In the former, we aim to improve the approximation of the underlying quantum mechanical problem. In the latter, we typically aim to reproduce a given level of theory at a lower computational cost. For example, a low test error on a DFT dataset measures how well we reproduce the teal curve, while the discrepancy between the teal and purple curves remains.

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

All results for H<sub>2</sub> were computed with PySCF (<span id="cite-sun2020"></span>[Sun et al., 2020](#ref-sun2020)). The exact results use full configuration interaction, which has no error for two electrons besides the finite basis. Energies use the cc-pVQZ basis. At $$R = 0.741$$ Å they are $$-1.1738$$ (exact), $$-1.1335$$ (Hartree-Fock), and $$-1.1665$$ hartree (PBE). The surfaces in the first animation use cc-pVTZ and the density values 0.012, 0.06, and 0.18 electrons per cubic bohr. The potential figure uses LDA, whose $$v_{\text{xc}}$$ is smooth away from the nuclei, and the matrix figure uses PBE in a small basis. The two orbital energies agree to the two digits shown. The box figures draw the exact formulas. The states of one electron around the two protons use aug-cc-pVQZ. The two average distances between the electrons were computed from the exact wavefunction and its density at $$R = 0.741$$ Å in the cc-pVTZ basis. The energies without repulsion in the filling figure add the two lowest one-electron energies, $$-1.284$$ and $$-0.612$$ hartree, to the nuclear repulsion of $$0.714$$. The PBE energies of the two spin states of an atom use cc-pVQZ. The two-site molecule is the Hubbard dimer, a common test case for DFT (<span id="cite-carrascal2015"></span>[Carrascal et al., 2015](#ref-carrascal2015)), with hopping $$t = \frac{1}{2}$$ and on-site repulsion $$U = 1$$. The code is in the <a href="https://github.com/sungsoo-ahn/sungsoo-ahn.github.io/tree/main/scripts">site repository</a>.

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

[^spin]: We leave the spin out of the notation until it matters, in the section on antisymmetry. $$\Psi$$ can be complex in general, but for a molecule without a magnetic field the ground state can be chosen real.

[^atomicunits]: Atomic units set $$\hbar = m_e = e = 4\pi\epsilon_0 = 1$$, which removes the constants from the equations. Energies are in hartree (1 hartree ≈ 27.2 eV ≈ 627.5 kcal/mol) and distances in bohr (1 bohr ≈ 0.529 Å).

[^triplet]: The middle panel shows another state of the molecule, the lowest one in which both electrons have the same spin (the triplet). By the exclusion principle they need two different spatial orbitals, and the wavefunction of the positions is $$[\phi_1(\mathbf{r}_1)\phi_2(\mathbf{r}_2) - \phi_2(\mathbf{r}_1)\phi_1(\mathbf{r}_2)]/\sqrt{2}$$. The orbitals come from a Hartree-Fock calculation.

[^unrestricted]: One can lower these energies by giving the two spins different orbitals (an unrestricted calculation). The energy at large distance then becomes correct for H<sub>2</sub>, but the state has spin up on one atom and spin down on the other, and the true ground state does not have this pattern.
