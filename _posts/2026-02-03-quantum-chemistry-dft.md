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

To compute even a single value of this function, we have to solve the Schrödinger equation. The main difficulty is the dimensionality of its solution, called the *wavefunction*. For a system with $$N$$ electrons, the spatial component of the wavefunction is defined on $$\mathbb{R}^{3N}$$. Although the input dimension increases linearly with the number of electrons, the number of values required to represent the function on a grid increases exponentially. Moreover, we can only indirectly observe the wavefunction through quantities such as energies, electron densities, and spectra.

Two families of methods tackle this problem, and they differ in what they approximate:

- **Wavefunction theory** (Hartree-Fock, coupled cluster, and others) keeps the wavefunction and gives it a structured form.
- **Density functional theory** (DFT) replaces the wavefunction with the electron density, a function in three dimensions that determines all ground-state properties.

Both approaches are actively studied in the ML community. In this post, I will use H<sub>2</sub> as a running example to explain what we approximate in each approach. The advantage of considering such a simple molecule is that we can actually solve the problem to high accuracy and compare the resulting energy curve with those obtained from Hartree-Fock and DFT.

Starting from the Schrödinger equation for the molecule, we will first fix the nuclei and consider several examples with a single electron. By adding the second electron, we will see why we need an approximation, how to formulate the problem as an optimization problem, and how the self-consistent field iteration arises in practice. I assume familiarity with basic concepts in ML such as parameterized models, loss functions, and marginal distributions.

## The Two Electrons of H<sub>2</sub>

Each hydrogen atom brings one proton and one electron. The molecule therefore has four particles: two protons with charge $$+1$$, and two electrons with charge $$-1$$. The protons alone would fly apart. The electrons hold them together, and most of this post is about what these two electrons do.

In the first figure, we drew the two electrons as a cloud, i.e., by their density. What does it mean for the electron density to be high near a proton? Suppose that we repeatedly prepare the molecule in the same state and measure the positions of the two electrons. In each measurement, we obtain two points. By aggregating these points over many measurements, we obtain the electron density shown in the figure. For example, at the equilibrium bond length, the expected numbers of electrons inside the three surfaces are 1.6, 1.0, and 0.3, respectively, from the outermost to the innermost surface.

The density does not say which of the two electrons we find at a given place. When the two atoms are far apart, we expect to find one electron near each proton. Can we then associate each electron with a particular proton in H<sub>2</sub>? The two electrons are indistinguishable, and by symmetry, either electron is equally likely to be found on either side of the molecule. We will use the indices 1 and 2 simply to denote their coordinates.

The density also does not say how the positions of the two electrons are related. Suppose that we observe one electron near the left proton. How does this observation affect the distribution of the other electron? Since the two electrons repel each other, we expect them to be farther apart than if their positions were independent.

We can check this with the same measurements. In each one, we record the distance between the two electrons. For comparison, we also need two electrons that do not know about each other. We obtain such a pair by taking one electron from one measurement and one electron from another. In this figure and in the later ones, protons are dark, and a rose bead is an electron found at one place.

{% include animation.liquid path="assets/img/blog/qc_shots.webp" still="assets/img/blog/qc_shots-still.webp" alt="Left: the hydrogen molecule as three nested purple surfaces with two dark protons. Pairs of rose beads joined by a rod appear one after another, until 800 beads fill the surfaces. At the end, a gray rod joins two beads from different measurements. Right: a histogram of the distance between the two electrons builds up. Its long-run curve in rose lies to the right of the gray dashed curve for electrons from two measurements." caption="Measuring the two electrons of H<sub>2</sub> at the bond length of 0.74 Å. Left: the protons (dark) and the three density surfaces of the first figure. Each measurement finds two electrons (rose beads), and the rod joins the newest pair. Right: the distances between the two electrons. The bars count the measurements on the left, and the curves show the result of many more. Rose: both electrons from the same measurement. Gray: one electron from each of two measurements." %}

In the left panel, each measurement adds two beads. A single pair tells us little about the density, but after 400 measurements the 800 beads are crowded around and between the protons. We find 633 of them inside the outermost surface, close to the expected $$1.6 \times 400 = 640$$.

The right panel shows how far apart the two electrons are. Both curves come from the same electron density, so they would coincide if the two electrons were independent. Instead, the rose curve is shifted to the right. The average distance between the electrons in H<sub>2</sub> is 1.15 Å, compared with 1.08 Å for electrons from two different measurements. The change is largest at short distances: the two electrons are closer than 0.5 Å in 7% of the measurements, compared with 11% for the independent pairs. The difference may look small, but we will see that it accounts for a significant part of the bond energy.

## What Is a Wavefunction?

In the language of probability, the electron density gives us a marginal distribution up to normalization, whereas the distance between the two electrons depends on their joint distribution. Quantum mechanics describes this joint distribution through another function, the **wavefunction**.

For the two electrons of H<sub>2</sub>, with the protons held in place, the wavefunction $$\Psi(\mathbf{r}_1, \mathbf{r}_2)$$ assigns a number to every arrangement of the two electrons.[^spin] This number can be positive or negative, or even complex, and we cannot measure it directly. What we can measure follows from it in two steps. First, we square its magnitude. This gives the joint probability density of finding one electron at $$\mathbf{r}_1$$ and the other at $$\mathbf{r}_2$$, so each measurement in the last figure is one sample from $$\lvert\Psi\rvert^2$$. Second, we integrate out one of the electrons and multiply by two, since there are two of them:

$$\rho(\mathbf{r}) = 2\int \lvert\Psi(\mathbf{r}, \mathbf{r}_2)\rvert^2\,d\mathbf{r}_2$$

This is the electron density, i.e., the purple cloud. In ML terms, the wavefunction plays a role similar to that of a latent variable. We never observe it, but everything that we do observe is generated from it. The analogy is not perfect. A latent variable is random, while the wavefunction is a fixed function, and the "decoder" from the wavefunction to the density is known: square, then integrate.

### Waves add before they are squared

If we only observe probabilities, why do we not work with them directly? The reason is that electrons behave in a way that a probability density alone does not explain. The simplest example is one electron that is shared by two protons, i.e., H<sub>2</sub> with one electron removed. With a single electron, there is nothing to integrate out, and $$\lvert\psi\rvert^2$$ is itself the electron density.

Suppose that an electron at the left proton alone has the wavefunction $$\phi_{\text{left}}$$, a peak at the proton that decays with distance, and that $$\phi_{\text{right}}$$ is the same peak at the right proton.[^peak] How do we describe an electron that belongs equally to both? If it simply spent half of its time in each of the two states, the probabilities would add:

$$\frac{1}{2}\,\phi_{\text{left}}^2 + \frac{1}{2}\,\phi_{\text{right}}^2$$

In quantum mechanics, the waves add instead, and there are two ways to do this with equal weights, $$\psi_{\pm} \propto \phi_{\text{left}} \pm \phi_{\text{right}}$$. Squaring gives

$$\psi_{\pm}^2 = \frac{\phi_{\text{left}}^2 + \phi_{\text{right}}^2 \pm 2\,\phi_{\text{left}}\,\phi_{\text{right}}}{2 \pm 2S}, \qquad S = \int \phi_{\text{left}}\,\phi_{\text{right}}\,d\mathbf{r}$$

where the denominator keeps the total probability at one, and the overlap $$S$$ is 0.75 at the bond length of H<sub>2</sub>.

The last term in the numerator is called **interference**. It has no counterpart when we add probabilities. How much does it matter? Halfway between the protons, both peaks have the same height $$h$$. Adding the probabilities gives $$h^2$$. With the plus sign, we obtain $$4h^2/(2 + 2S) = 1.14\,h^2$$. With the minus sign, the two waves cancel and we obtain exactly zero.

{% include animation.liquid path="assets/img/blog/qc_shared.webp" still="assets/img/blog/qc_shared-still.webp" alt="Left: a purple wave over a half disk with two dark protons, and below it the square of the wave. With equal signs, the wave has two peaks joined by a bridge. As the sign of the right wave changes, its peak turns into a pit, and the square shows two separate peaks with zero density between them. Right: along the line through both protons, the purple density lies above the gray dashed curve in the middle for equal signs and touches zero for opposite signs." caption="One electron shared by the two protons of H<sub>2</sub> (dark, H). The number in the equation is the weight of the right wave. It moves from \(+1\) to \(-1\) and back. Left: the wave \(\psi\) (top) and its square (bottom) in a plane through both protons, with the front half cut away. The two pictures have different vertical scales. Right: the probability density along the line through both protons. Purple: the waves are added and then squared. Gray: the two probabilities are added. The dots mark the point halfway between the protons." %}

The figure changes nothing except the weight of the right wave. When both waves have the same sign, they reinforce each other between the protons, and the purple curve lies above the gray one there. The electron is found between the protons more often than a sum of probabilities would allow. In this region it attracts both protons at once, which helps to hold them together. When the signs are opposite, the wave crosses zero, and the electron is never found halfway. Halfway through the change, the weight is zero and the electron belongs to the left proton alone.

The gray curve, in contrast, is the same for both signs. If we only kept track of the two probabilities, we could not tell the two cases apart, although a measurement of many such electrons can. This is why the basic object is the wave and not the probability. Note that only the relative sign of the two parts matters. Flipping the sign of the whole wavefunction changes nothing that we can measure.

## The Equation Behind the Curve

How do we find the wavefunction of a given molecule? Let us write it down for $$N$$ electrons at positions $$\mathbf{r}_i \in \mathbb{R}^3$$ and $$M$$ nuclei at positions $$\mathbf{R}_A \in \mathbb{R}^3$$. Since the nuclei are quantum particles as well, the full wavefunction $$\Psi(\mathbf{r}_1, \ldots, \mathbf{r}_N, \mathbf{R}_1, \ldots, \mathbf{R}_M)$$ assigns a number to every arrangement of all the particles, and $$\lvert\Psi\rvert^2$$ is their joint probability density. The states of definite energy solve an eigenvalue problem:

> **The Schrödinger equation.**
>
> $$\hat{H}\,\Psi = E\,\Psi$$
>
> The Hamiltonian $$\hat{H}$$ is what we know. It is an operator that encodes how the particles move and interact. The wavefunction $$\Psi$$ is the unknown, and the energy $$E$$ is what we want.
{: .block-definition }

Applying $$\hat{H}$$ to $$\Psi$$ returns the same function scaled by $$E$$. For nuclei with masses $$m_A$$ and charges $$Z_A$$, the Hamiltonian is a sum of five terms:

$$\begin{aligned}
\hat{H} = \; & \note{amber}{-\sum_i \frac{1}{2}\nabla_i^2}{electron kinetic} \; \note{amber}{- \sum_A \frac{1}{2m_A}\nabla_A^2}{nuclear kinetic} \\[2.8em]
& + \note{rose}{\sum_{i<j} \frac{1}{\lvert\mathbf{r}_i - \mathbf{r}_j\rvert}}{electrons repel} \; \note{indigo}{- \sum_{i,A} \frac{Z_A}{\lvert\mathbf{r}_i - \mathbf{R}_A\rvert}}{nuclei attract electrons} + \note{gray}{\sum_{A<B} \frac{Z_A Z_B}{\lvert\mathbf{R}_A - \mathbf{R}_B\rvert}}{nuclei repel}
\end{aligned}$$

We use atomic units throughout.[^atomicunits] The first line contains the operators of the kinetic energy, where $$\nabla_i^2$$ is the Laplacian, i.e., the sum of the second derivatives with respect to the three coordinates of electron $$i$$. The second line contains the potential energy, which depends only on the distances between the particles.

Why does a second derivative describe kinetic energy? In quantum mechanics, a wave $$\sin(kx)$$ describes a particle whose momentum has magnitude $$k$$, so a shorter wavelength corresponds to a faster particle. Applying $$-\frac{1}{2}\frac{d^2}{dx^2}$$ to this wave multiplies it by $$\frac{1}{2}k^2$$, which is the familiar kinetic energy $$\frac{1}{2}p^2$$ of a particle with unit mass and momentum $$p = k$$.

One property of the electrons is missing from these five terms. Besides its position, each electron has a **spin**. If we measure it along a given axis, we find one of two results, which we call up and down. The spin makes the electron a tiny magnet, and this magnet interacts with the motion of the electron around the nuclei. This effect is called spin-orbit coupling. In this post, we leave it out, together with the other effects of relativity. What remains is the non-relativistic Hamiltonian above. This is a good approximation for light atoms such as hydrogen, but not for heavy ones such as gold.

Since this Hamiltonian contains only positions, we can leave the spin out of the notation for now. It will return when there is more than one electron, because the spins then decide which wavefunctions are allowed.

What does it mean to apply this operator to a wavefunction, and what is special about a solution? Let us look at one of the two atoms of H<sub>2</sub>, i.e., one electron and one proton, which we hold fixed at the origin. Only two of the five terms remain, and each is a familiar kind of energy.

The first is the kinetic energy, i.e., the energy that the electron has because it moves. The second is the attraction, i.e., the potential energy due to the pull of the proton on the electron. It depends only on the distance $$r = \lVert\mathbf{r}\rVert$$ between the two and equals $$-1/r$$. It is almost zero when the electron is far away, and it becomes more and more negative as the electron comes closer.

These numbers are in atomic units. Distances are measured in bohr, where 1 bohr is about 0.53 Å, and energies in hartree, where 1 hartree is about 627.5 kcal/mol, or almost six times the bond energy of H<sub>2</sub>. For example, at a distance of 1 bohr from the proton, the attraction is $$-1$$ hartree. Applied to a wavefunction $$\psi$$, the two terms are

$$\hat{H}\,\psi = \note{amber}{-\frac{1}{2}\nabla^2\psi}{kinetic} \; \note{indigo}{- \frac{1}{r}\,\psi}{attraction}$$

A function goes in, and another function comes out. If we store $$\psi$$ as a vector of its values on a grid, $$\hat{H}$$ becomes a symmetric matrix. The attraction is its diagonal part, since it multiplies each value by the number $$-1/r$$ at that point. The kinetic term compares each value with the average of its neighbors, which is what a Laplacian does. The Schrödinger equation asks for the eigenvectors of this matrix.

To see how much this asks for, suppose that we do not know the solution and try the guess $$\psi = e^{-r^2}$$. For a function of the distance only, the Laplacian is $$\nabla^2\psi = \psi'' + \frac{2}{r}\psi'$$, which gives

$$\hat{H}\,\psi = \Bigl(\note{amber}{3 - 2r^2}{kinetic} \; \note{indigo}{- \frac{1}{r}}{attraction}\Bigr)\,\psi$$

At $$r = \frac{1}{2}$$ the bracket is $$2.5 - 2 = 0.5$$, and at $$r = 1$$ it is $$1 - 1 = 0$$. The equation $$\hat{H}\psi = E\psi$$ requires the same number $$E$$ at every point, so our guess is not a solution. Now try $$\psi = e^{-r}$$:

$$\hat{H}\,\psi = \Bigl(\note{amber}{\frac{1}{r} - \frac{1}{2}}{kinetic} \; \note{indigo}{- \frac{1}{r}}{attraction}\Bigr)\,\psi = -\frac{1}{2}\,\psi$$

The two terms with $$1/r$$ cancel, and the same number $$E = -\frac{1}{2}$$ remains everywhere. The figure moves from the guess to the solution:

{% include animation.liquid path="assets/img/blog/qc_apply.webp" still="assets/img/blog/qc_apply-still.webp" alt="Left: a purple surface over a half disk with a dark proton at its center, and below it the surface that the Hamiltonian returns. For the guess, a smooth bell turns into a ring-shaped hill with a deep hole. For the solution, a sharp peak turns into the same peak upside down at half the height. Right: the kinetic curve in amber and the attraction curve in blue add up to a purple curve, which changes with distance for the guess and is flat at minus one half for the solution." caption="The Hamiltonian acting on the electron of one hydrogen atom, from the guess \(e^{-r^2}\) to the solution \(e^{-r}\). Left: the wave \(\psi\) (top) and the result \(\hat{H}\psi\) (bottom) in a plane through the proton (dark), at the same scale. The front half is cut away, and the thin line marks zero. The deep hole of the guess is cut off. Right: the energy of motion (amber), the pull of the proton (blue), and their sum (purple), each divided by \(\psi\). Distances are in bohr and energies in hartree. The dots at \(r = \frac{1}{2}\) and \(r = 1\) are the numbers in the text." %}

On the left, the wave goes in at the top and the result comes out at the bottom. For the guess, the two have different shapes. For the solution, the result is the wave itself, turned upside down because $$E$$ is negative, and half as tall because $$\lvert E\rvert = \frac{1}{2}$$.

The right panel shows how this happens. After dividing by $$\psi$$, each curve is an energy at the given distance from the proton. The attraction (blue) is the same $$-1/r$$ for every wave, and it becomes very strong nearby. The kinetic part (amber) is the one that depends on the shape of the wave. The sharp peak of $$e^{-r}$$ is exactly what makes it large enough near the proton to cancel the attraction. Farther away, the attraction fades and the kinetic part has to fall as well. It even becomes negative there, although its average over all positions is always positive, as we will see below.

Solving the Schrödinger equation therefore means finding a shape for which the kinetic and potential energies add up to the same number everywhere. For H<sub>2</sub>, this has to hold for every arrangement of the two electrons, which is much harder to achieve.

The Schrödinger equation has many solutions, one for each possible state. The one with the lowest energy is the **ground state**, and it is the one we want.

For the hydrogen atom, the ground state is the $$e^{-r}$$ that we just checked. Its energy explains the zero line of the first figure. Two separate atoms have the energy $$2 \times (-\frac{1}{2}) = -1$$ hartree, while the molecule has $$-1.174$$ hartree at the bottom of the well. The difference of 0.174 hartree is the 109 kcal/mol of the bond.

### Holding the nuclei fixed

For the hydrogen atom, we held the proton fixed without giving a reason. We would like to do the same for H<sub>2</sub>, because the full wavefunction depends on the positions of the two protons as well as those of the two electrons. A proton is approximately 1836 times as massive as an electron, and the other nuclei are even heavier. Hence, it is reasonable in many cases to assume that the electrons adjust to a change in the positions of the nuclei on a much shorter time scale than that of the nuclear motion.

How large is this difference for H<sub>2</sub>? If we stretch the bond a little and let go, the two protons swing back and forth once every 7.6 femtoseconds (1 fs is $$10^{-15}$$ seconds). If we instead push the electron cloud to one side, it swings back and forth once every 0.33 fs, more than twenty times faster.[^timescales] From the point of view of the electrons, the protons hardly move.

This motivates the **Born-Oppenheimer approximation**. We first fix the positions of the nuclei and solve the Schrödinger equation for the electrons. We can then use the resulting energy as a function of the nuclear positions to describe the motion of the nuclei. This is exactly how we obtained each point on the curve in the introduction. The figure shows the two steps for H<sub>2</sub>:

{% include animation.liquid path="assets/img/blog/qc_clamped.webp" still="assets/img/blog/qc_clamped-still.webp" alt="Step 1: two dark protons are held at seven distances, one after another. Each time, a purple electron cloud appears around them and a point is added to an energy plot. The points form a curve with a minimum at 0.74 angstrom. Step 2: the protons swing between 0.54 and 1.10 angstrom, a dark dot moves along the curve, and the cloud follows." caption="The Born-Oppenheimer approximation for H<sub>2</sub>. Step 1: the protons (dark) are held at a distance \(R\), and solving for the electrons (purple cloud) gives one point of the energy curve. Step 2: the protons move on this curve, starting from a stretched bond of 1.10 Å. At each distance, the cloud is the one from step 1." %}

In the first step, time stands still. We hold the protons at a distance $$R$$, solve for the two electrons, and add one point to the energy plot. After repeating this for several distances, the points trace out the curve from the introduction.

In the second step, we no longer solve for the motion of the electrons. The protons move like a ball that rolls in the valley of the curve, where the slope gives the force. We release them at 1.10 Å. They speed up toward the bottom at 0.74 Å, run up the steep wall until 0.54 Å, and return. The cloud simply takes the shape that belongs to the current distance.

This is reasonable because the electrons are more than twenty times faster than the protons, so they have plenty of time to adjust. The approximation becomes unreliable when the electrons respond slowly, which happens when another electronic state has almost the same energy. For H<sub>2</sub> near its bond length, the next such state is far away.

With fixed nuclei, their kinetic energy drops out, and their repulsion is a constant that we can add at the end. An equation for the electrons alone remains:

> **Electronic Schrödinger equation.** For fixed nuclei,
>
> $$\hat{H}_{\text{elec}}\,\Psi(\mathbf{r}_1, \ldots, \mathbf{r}_N) = E_{\text{elec}}\,\Psi(\mathbf{r}_1, \ldots, \mathbf{r}_N)$$
>
> $$\hat{H}_{\text{elec}} = \note{amber}{-\sum_{i} \frac{1}{2}\nabla_i^2}{$\hat{T}$: kinetic} + \note{rose}{\sum_{i<j} \frac{1}{\lvert\mathbf{r}_i - \mathbf{r}_j\rvert}}{$\hat{V}_{ee}$: repulsion} + \note{indigo}{\sum_{i} v_{\text{ext}}(\mathbf{r}_i)}{nuclei}$$
>
> The nuclei appear only through the external potential $$v_{\text{ext}}(\mathbf{r}) = -\sum_A Z_A/\lvert\mathbf{r} - \mathbf{R}_A\rvert$$.
{: .block-definition }

For H<sub>2</sub>, the electronic wavefunction $$\Psi(\mathbf{r}_1, \mathbf{r}_2)$$ is a function of six numbers, three for each electron. The energy at given nuclear positions is

$$E(\mathbf{R}_1, \ldots, \mathbf{R}_M) = E_{\text{elec}} + \sum_{A<B} \frac{Z_A Z_B}{\lvert\mathbf{R}_A - \mathbf{R}_B\rvert}$$

This function of the nuclear coordinates is called the **potential energy surface**. Note that the second term, i.e., the repulsion between the nuclei, accounts for the steep increase in energy at small distances in the first figure. To simulate the motion of the nuclei on this surface, we need to repeatedly solve the electronic problem. In the remainder of this post, we denote the electronic Hamiltonian by $$\hat{H}$$.

### A single electron in a one-dimensional box

For the hydrogen atom, we only checked a solution that we already knew. How can we find the solutions and their energies? Before we turn to H<sub>2</sub>, let us consider a simpler problem for which we can obtain an analytical solution. Suppose that a single electron is confined to a one-dimensional interval between $$x = 0$$ and $$x = L$$. Here, the two walls play the role of confining the electron, which was previously due to its attraction to the nuclei. In the absence of any potential inside the box, we only have the kinetic energy term.

$$-\frac{1}{2}\,\psi''(x) = E\,\psi(x), \qquad \psi(0) = \psi(L) = 0$$

The electron cannot be inside a wall, so the wavefunction has to reach zero at both ends.

What should such a wavefunction look like? Think first of a small ball in the box. No force acts on it between the walls, so it keeps its speed. When it hits a wall, it turns around. It therefore always has the same amount of momentum, half of the time to the right and half of the time to the left.

For an electron, a definite momentum $$k$$ means a traveling wave $$e^{ikx} = \cos(kx) + i\sin(kx)$$, and moving to the left with the same speed means $$e^{-ikx}$$. On its own, neither of them can describe an electron in a box. The square $$\lvert e^{ikx}\rvert^2 = 1$$ is the same everywhere, so the electron would be as likely at the walls as anywhere else. However, an electron that bounces back and forth needs both waves, and we know from the two protons that waves can cancel. We combine them such that they cancel at the left wall:

$$\note{gray}{e^{ikx}}{moving right} \; \note{gray}{- \, e^{-ikx}}{moving left} = 2i\,\sin(kx)$$

The sine is thus a wave together with its own reflection from the walls:

{% include animation.liquid path="assets/img/blog/qc_bounce.webp" still="assets/img/blog/qc_bounce-still.webp" alt="Left: three ribbons between two walls. The top wave travels to the right, the middle one travels to the left, and their sum at the bottom swings up and down in place and is always zero at both walls and in the middle. Right: the chance to find the electron is flat for each traveling wave and has two humps for the sum." caption="An electron that bounces between two walls. Left: a wave moving to the right, its reflection moving to the left, and their sum. The waves are complex, and the ribbons show their imaginary part as time passes. Right: the squared magnitude of each wave. It is flat for each traveling wave. For the sum, it has two humps that do not change in time." %}

The two waves at the top run in opposite directions, and neither of them stays at zero at the walls. Their sum does not travel. It swings up and down in place, and it is zero at both walls at all times. At the left wall, this is true for every $$k$$. At the right wall, it is true only because we picked a suitable $$k$$, and we will see below which ones are suitable. This is what happens on a guitar string: the pluck runs to both ends, comes back, and what remains is a standing wave.

The right panel shows where the electron is found. For each traveling wave alone, it is equally likely to be anywhere. For the sum, this is no longer true. Where the two waves reinforce each other, the electron is found often, and where they cancel, it is never found, although a ball would pass through every point. This is the interference term again. The global factor $$2i$$ has no effect on what we measure, so we can write the wave as $$\sin(kx)$$.

The equation tells the same story. There is no potential inside the box, so the kinetic energy has to add up to $$E$$ on its own at every point. Read the equation as $$\psi'' = -2E\,\psi$$. Where $$\psi$$ is positive it bends down, and where $$\psi$$ is negative it bends up. The curve always turns back toward zero, so it is a wave. A larger $$E$$ bends it more strongly, so the wave oscillates faster. Starting from zero at the left wall, the solution is $$\psi(x) \propto \sin(\sqrt{2E}\,x)$$. This is the sine from above with $$k = \sqrt{2E}$$, i.e., the energy is the familiar $$\frac{1}{2}k^2$$.

So far, we have only used the boundary condition at the left end of the box. For which values of $$E$$ does the solution also satisfy the boundary condition at the right end?

We can find out by trial and error. Pick an energy $$E$$. The wave starts at zero on the left wall, and the equation fixes how fast it bends from there on, so there is no freedom left. When the wave arrives at the right wall, it has some value $$\psi(L)$$. If this value is not zero, the electron could be found at the wall, and the energy is not allowed. The value $$\psi(L)$$ therefore tells us by how much the wave misses. We call the lowest energy without a miss $$E_1$$ and slowly turn up the energy:

{% include animation.liquid path="assets/img/blog/qc_box.webp" still="assets/img/blog/qc_box-still.webp" alt="Left: a ribbon shaped like a wave starts at zero on the left wall. At the right wall, a thick bar connects its end to the zero line. As the energy rises, the wave oscillates faster and its end moves up and down. The bar disappears when one, two, or three half-waves fit. Right: the length of the bar plotted against the energy. The curve swings around zero and crosses it at E1, 4E1, and 9E1." caption="Trying energies for an electron in a box. Left: the wave \(\psi(x)\) that starts at zero on the left wall, at the energy given above it. The thin line marks zero. The thick bar is the value \(\psi(L)\) at the right wall, i.e., by how much the wave misses zero there. Right: the same bar, drawn at the energy that we try. The curve collects the values for all energies tried so far. The energy is allowed only where the curve crosses zero, which happens at \(E_1\), \(4E_1\), and \(9E_1\). The next one, at \(16E_1\), is not shown." %}

The two panels show the same bar. For example, at $$E = 2E_1$$ the wave turns around too early and reaches the right wall at $$\psi(L) = -0.96$$, almost as far below zero as it can get. This gives one point of the curve on the right. As we increase the energy further, the wave gets shorter, and its end moves back up. At $$4E_1$$, the bar disappears. The wave now ends at zero on both walls, so this energy is allowed. Between $$E_1$$ and $$4E_1$$, there is no such energy.

A wave fits only if a whole number of half-waves spans the box, $$\sqrt{2E}\,L = n\pi$$. This gives

$$E_n = \frac{n^2\pi^2}{2L^2} = n^2 E_1, \qquad n = 1, 2, 3, \ldots$$

Hence, only a discrete set of energies $$E$$ satisfies the boundary conditions. The solution with the lowest energy, i.e., the ground state, corresponds to $$n = 1$$. Note that the curve in the figure represents the wavefunction. To compute the probability of observing the electron in a given interval, we need to integrate $$\lvert\psi\rvert^2$$ over the interval. For example, the probability of finding the electron in the middle half of the box is approximately 82% in the ground state.

The ground-state energy is not zero. An electron in a box can never be fully at rest, and in a box half as wide its energy is four times larger. The effect is not small. In a box of 2 Å, about the size of our molecule, $$E_1$$ is 217 kcal/mol, twice the bond energy of H<sub>2</sub>.

### From one proton to two

In the molecule, there are no walls. What keeps the electron in place is the pull of the two protons, which are 0.74 Å apart. We leave the second electron out for the moment, so there is still a single electron, and we put the pull of both protons in $$v_{\text{ext}}$$:

$$\note{amber}{-\frac{1}{2}\nabla^2\psi(\mathbf{r})}{kinetic} + \note{indigo}{v_{\text{ext}}(\mathbf{r})\,\psi(\mathbf{r})}{pull of both protons} = E\,\psi(\mathbf{r})$$

Where is this electron? The figure shows its two lowest states, next to those of the box:

{% include animation.liquid path="assets/img/blog/qc_wells.webp" still="assets/img/blog/qc_wells-still.webp" alt="Four surfaces that sway gently while rose beads collect on them. Left column: the two lowest waves in a box, a single arch below and a wave with a hill and a valley above. Right column: the two lowest states of one electron around two protons, a hill with two peaks marked H below, and a peak and a pit marked H above. The beads gather on the hills and in the valleys and avoid the line where the wave is zero." caption="The two lowest states of one electron. The height of each surface is the wave \(\psi\), and the arrow orders the states by energy. (a) In a box. (b) Around the two protons of H<sub>2</sub> (H), in a plane through both, with energies in hartree. Each rose bead is one measurement of the electron, drawn from \(|\psi|^2\)." %}

Let us first compare the ground states in the bottom row. In both cases, the wavefunction has the same sign throughout the interior of the domain. In the molecular system, the density is concentrated near the two protons and in the region between them, where the electron is attracted to both protons.

In contrast, the wavefunctions in the top row change sign. Recall that the probability density is given by $$\lvert\psi\rvert^2$$. Hence, we can observe the electron on either side of the sign change, but the probability density vanishes where the wavefunction changes sign. In the molecular system, this corresponds to the plane halfway between the two protons.

There are also two differences. In the molecular system, the wavefunction decays gradually as we move away from the protons, whereas in the box, we imposed a zero boundary condition at a finite distance. Also, the energies in (b) are negative since we set the energy of an electron infinitely far from the protons to zero.

We will use these two states again when discussing how to assign two electrons to the orbitals of H<sub>2</sub>.

## From One Electron to Many

### Why two electrons are harder than one

So far, every example had a single electron. H<sub>2</sub> has two. What changes when we add the second one?

Suppose first that the two electrons do not repel each other. Then each of them can be in the lowest state of the last figure, no matter what the other one does. The total energy is $$2 \times (-1.28)$$ plus the nuclear repulsion of $$0.71$$, i.e., $$-1.85$$ hartree. However, the ground-state energy of H<sub>2</sub> is approximately $$-1.17$$ hartree. The error of 0.68 hartree is about four times the bond energy itself, so we cannot ignore the repulsion.

The repulsion $$1/\lvert\mathbf{r}_1 - \mathbf{r}_2\rvert$$ depends on both positions at once. Where one electron is likely to be depends on where the other one is, so we cannot solve for one electron at a time. We have to find $$\Psi(\mathbf{r}_1, \mathbf{r}_2)$$ as a single function of six coordinates, and there is no simple formula for it, as there was for the box and the hydrogen atom.

Can we leave this to a computer? We could store the wavefunction on a grid, so that $$\hat{H}$$ becomes a matrix, and compute its lowest eigenvector. With 100 grid points per dimension, a single electron needs $$100^3 = 10^6$$ values. For H<sub>2</sub>, we need one value for every combination of the two positions, which is already $$10^6 \times 10^6 = 10^{12}$$. For a single water molecule with ten electrons, it is $$10^{60}$$. In general, we need $$G^{3N}$$ values for $$G$$ points per dimension and $$N$$ electrons. Beyond the smallest molecules, we cannot even store the solution.

### Parameterizing the wavefunction

If we cannot store the value at every point, we can describe the wavefunction by a smaller number of parameters. This is what we do in ML when we represent a function of many inputs by a neural network instead of a table. We choose a family of wavefunctions, called an **ansatz**, and search for the solution only within this family.

The hydrogen atom gives us the smallest possible example. Suppose that we do not know its solution. We only expect that the electron stays near the proton, but not how near. This suggests a family with a single parameter,

$$\psi_s(\mathbf{r}) \propto e^{-r/s}$$

where the length $$s$$ sets the size of the electron cloud. For H<sub>2</sub>, we will need a richer family with more parameters.

How do we choose the parameters? In ML, we would fit them to data. Here, we have no examples of the true wavefunction. All we have is the Hamiltonian, so we need a number that we can compute from it and that tells us how good a guess is.

### The variational principle

The number we are looking for is the energy. To see why, recall that the ground state is the solution of an eigenvalue problem with the lowest eigenvalue. Such a solution can also be found by minimization. This is a mathematical property of eigenvalue problems and does not need any physics. Consider a symmetric matrix $$\mathbf{A}$$ with eigenvalues $$\lambda_0 \leq \lambda_1 \leq \cdots$$ and orthonormal eigenvectors $$\mathbf{u}_k$$. We can write any unit vector as $$\mathbf{x} = \sum_k c_k \mathbf{u}_k$$ with $$\sum_k c_k^2 = 1$$, which gives

$$\mathbf{x}^\top \mathbf{A}\,\mathbf{x} = \sum_k c_k^2\,\lambda_k \;\geq\; \lambda_0$$

The sum is a weighted average of the eigenvalues, so it cannot be smaller than the smallest one. It is equal to $$\lambda_0$$ exactly when $$\mathbf{x}$$ is an eigenvector for $$\lambda_0$$. Hence, instead of solving $$\mathbf{A}\mathbf{x} = \lambda\mathbf{x}$$, we can minimize $$\mathbf{x}^\top \mathbf{A}\,\mathbf{x}$$ over unit vectors.

On a grid, $$\hat{H}$$ is such a symmetric matrix. The same property therefore holds for the Schrödinger equation. The unit vector becomes a normalized wavefunction, the product becomes an integral, and the lowest eigenvalue is the ground-state energy $$E_0$$:

> **Variational principle.** For any normalized trial wavefunction $$\tilde{\Psi}$$ that is allowed for the electrons,
>
> $$\langle\tilde{\Psi}\mid\hat{H}\mid\tilde{\Psi}\rangle = \int \tilde{\Psi}^*\,\hat{H}\,\tilde{\Psi}\;d\mathbf{r}_1 \cdots d\mathbf{r}_N \;\geq\; E_0$$
>
> with equality exactly when $$\tilde{\Psi}$$ is a ground state.
{: .block-lemma }

The integral also has a physical meaning. If we measure the energy of the state $$\tilde{\Psi}$$ many times, it is the average of the results. We write it as $$\langle\hat{H}\rangle$$ for short.

Let us be careful with the word "energy" here. The Hamiltonian $$\hat{H}$$ is an operator, which turns a wavefunction into another function. The average $$\langle\hat{H}\rangle$$ is a single number for each wavefunction, and this is what we mean by the energy of a wavefunction. Since $$\hat{H}$$ is a sum of terms, so is this number. For example, the kinetic energy of a wavefunction is the number $$\langle\hat{T}\rangle$$, and the repulsion is the number $$\langle\hat{V}_{ee}\rangle$$.

This gives us a loss function. The parameterized wavefunction is the model, its average energy is the loss, and a lower loss means that we are closer to the ground-state energy. In contrast to most of ML, we do not need any training data.

Let us try this on the hydrogen atom with the family $$\psi_s(\mathbf{r}) \propto e^{-r/s}$$ and look for the size $$s$$ with the lowest energy.

For this, we need the two parts of the energy as functions of $$s$$. The average attraction to the proton is the expectation of $$-1/r$$ under the probability density $$\lvert\psi\rvert^2$$, which is $$-1/s$$. For the kinetic term of a wavefunction that vanishes far away, integration by parts gives

$$\langle \hat{T} \rangle = -\frac{1}{2}\int \psi^*\,\nabla^2 \psi \; d\mathbf{r} = \frac{1}{2}\int \lvert\nabla \psi\rvert^2 \; d\mathbf{r}$$

This is never negative, and in ML terms it is a smoothness penalty. A wavefunction that is squeezed into a small region must rise and fall steeply, so confinement costs energy. This is the $$1/L^2$$ we saw in the box. For our guess, $$\lvert\nabla\psi\rvert = \lvert\psi\rvert/s$$, so the kinetic energy is $$1/(2s^2)$$. Together,

$$E(s) = \note{amber}{\frac{1}{2s^2}}{kinetic} \; \note{indigo}{- \frac{1}{s}}{attraction}$$

{% include animation.liquid path="assets/img/blog/qc_atom.webp" still="assets/img/blog/qc_atom-still.webp" alt="Left: a cloud of rose dots around a nucleus shrinks to a tight ball and then relaxes to a medium size. Right: the kinetic energy rises steeply as the cloud shrinks, the attraction falls, and their sum has a minimum at size one." caption="Lowering the energy of a guess for one hydrogen atom. Left: its single electron, measured 900 times. Each rose dot is one result, drawn from \(|\psi|^2\). The circle has radius \(s\). Right: the energy at this size. A large cloud wastes attraction, and a small cloud costs too much kinetic energy. The total is lowest at \(s = 1\) bohr, where \(E = -\frac{1}{2}\) hartree." %}

The 900 points in the left panel are independent samples of the position of a *single* electron. As we vary $$s$$, the radius of the circle, the right panel shows the kinetic energy, the attraction, and their sum. If the cloud is too large, the electron is far from the proton and we lose attraction. If it is too small, the kinetic energy grows as $$1/s^2$$, faster than the attraction, which is why the electron does not collapse onto the proton.

Setting $$E'(s) = 0$$ gives $$s = 1$$ and $$E = -\frac{1}{2}$$, which is the solution $$e^{-r}$$ from before. We found it by minimizing a number, without solving the equation. The result is exact here only because our family of guesses contains the true ground state. Otherwise, the minimum would lie above the ground-state energy.

For H<sub>2</sub>, the recipe is the same, and only the family is missing. This is where the two approaches from the introduction part ways. Wavefunction theory chooses a structure for $$\Psi$$. Its simplest version is Hartree-Fock, which we discuss first, and more accurate versions build on it. DFT avoids $$\Psi$$ and minimizes the energy over the electron density instead.

## Hartree-Fock: One Orbital at a Time

How can we write down a family of wavefunctions for two electrons? We already know how to describe a single electron by a function of three coordinates. Hartree-Fock builds the wavefunction of all the electrons from such functions, and then uses the variational principle to find the best ones.

### Independent electrons

The simplest structure is a product. Give each electron its own function of three coordinates, called an **orbital**:

$$\Psi(\mathbf{r}_1, \ldots, \mathbf{r}_N) = \phi_1(\mathbf{r}_1)\,\phi_2(\mathbf{r}_2) \cdots \phi_N(\mathbf{r}_N)$$

This is the Hartree product. The joint probability $$\lvert\Psi\rvert^2$$ factorizes as well, so the electrons are statistically independent. It is a mean-field model in the same sense as in variational inference. Instead of one function in $$3N$$ dimensions we need $$N$$ functions in three dimensions. The price is that each electron can only respond to the average of the others and not to where they are at this moment. We will come back to this price.

### Electrons with the same spin keep apart

The product has another problem. It allows both electrons to be at the same place. In nature, two electrons with the same spin are never found at the same position. This is not a consequence of their repulsion, and the Schrödinger equation does not tell us about it. It is a separate rule, called the **Pauli exclusion principle**. Two electrons with opposite spins are free to meet.

How can we build this rule into the wavefunction? Let us place two electrons with the same spin in the one-dimensional box and ignore their repulsion. We use the two lowest states of the box, $$\phi_1$$ and $$\phi_2$$, i.e., the purple and the teal ribbon from before. We take their product and subtract a copy in which the two electrons are swapped:

$$\Psi(x_1, x_2) = \frac{\phi_1(x_1)\,\phi_2(x_2) - \phi_2(x_1)\,\phi_1(x_2)}{\sqrt{2}}$$

When both electrons are at the same place, i.e., $$x_1 = x_2$$, the two terms are equal and cancel. The probability of this arrangement is therefore zero. With only two coordinates, we can draw the full wavefunction as a surface over a square:

{% include animation.liquid path="assets/img/blog/qc_two.webp" still="assets/img/blog/qc_two-still.webp" alt="A colored surface over a square with axes x1 and x2. It starts with a rose hill and a blue valley cut across the diagonal. As the swapped copy is subtracted, the hill and the valley move to opposite sides of the diagonal, and the surface along the diagonal becomes flat at zero." caption="Two electrons with the same spin in a box. Each point of the square is one arrangement of both electrons. The height is \(\Psi(x_1, x_2)\), positive in rose and negative in blue. The surface starts as the product of the two lowest states. Subtracting the swapped copy pulls it to zero along the dark line, where both electrons would be at the same place." %}

A point of the square is not a place in the box. It says where both electrons are at once: $$x_1$$ is the position of electron 1, and $$x_2$$ is the position of electron 2. On the diagonal, they are at the same place.

At the start, the dark line runs over the hill, so it is quite likely to find the two electrons close to each other. At the end it lies flat at zero. What remains is a hill and a valley on opposite sides of the line. On the hill, electron 1 is farther to the right than electron 2. In the valley they have traded places, and the sign is flipped. The probability that the two electrons are within a tenth of the box length of each other drops from 20% to 1.6%. The two electrons can still be in the same half of the box, but the probability of this drops from 50% to 14%. They avoid each other even though nothing in the equation pushes them apart.

If we swap the two electrons in the formula above, $$\Psi$$ changes its sign. This turns out to be the general form of the rule. Let $$\mathbf{x} = (\mathbf{r}, \sigma)$$ denote the position and the spin of an electron. For any number of electrons, the wavefunction has to be antisymmetric, i.e.,

$$\Psi(\ldots, \mathbf{x}_i, \ldots, \mathbf{x}_j, \ldots) = -\Psi(\ldots, \mathbf{x}_j, \ldots, \mathbf{x}_i, \ldots)$$

If two electrons have the same position and the same spin, the swap changes nothing, so $$\Psi = -\Psi = 0$$. To satisfy this for more than two electrons, we use a determinant, because swapping two of its rows flips the sign:

> **Slater determinant.** Let $$\psi_1, \ldots, \psi_N$$ be orthonormal spin orbitals, each a spatial orbital times a spin state. Then
>
> $$\Psi(\mathbf{x}_1, \ldots, \mathbf{x}_N) = \frac{1}{\sqrt{N!}} \begin{vmatrix} \psi_1(\mathbf{x}_1) & \cdots & \psi_N(\mathbf{x}_1) \\ \vdots & \ddots & \vdots \\ \psi_1(\mathbf{x}_N) & \cdots & \psi_N(\mathbf{x}_N) \end{vmatrix}$$
{: .block-definition }

For two electrons with the same spin, this is the product minus its swapped copy. If two columns are equal, the determinant is zero, so each spin orbital holds at most one electron. A spatial orbital therefore holds at most two, one for each spin. For H<sub>2</sub>, this leaves two ways to fill the two lowest states:

{% include figure.liquid loading="lazy" path="assets/img/blog/qc_filling.svg" class="img-fluid" zoomable=true alt="Two panels, each with the purple lowest state below and the teal second state above. Left: two rose arrows, one up and one down, sit on the purple level. The energy is minus 1.85 hartree without repulsion and minus 1.17 with it. Right: one up arrow sits on the purple level and one up arrow on the teal level. The energy is minus 1.18 hartree without repulsion and minus 0.78 with it." caption="Where the two electrons of H<sub>2</sub> go. Each rose arrow is one electron, and its direction is the spin. (a) With opposite spins, both fit into the lowest state. (b) With the same spin, one electron has to take the second state. Below: the energy of the molecule at 0.74 Å. The first line is for the electrons as drawn, which do not repel each other. The second line comes from a separate exact calculation with the repulsion, for which the arrows are only an approximate picture." %}

Let us first ignore the repulsion. With opposite spins, both electrons take the purple state, which gives the $$-1.85$$ hartree we computed earlier. With the same spin, one electron has to take the teal state, and the energy is only $$-1.18$$ hartree. The repulsion raises the two energies to $$-1.17$$ and $$-0.78$$ hartree. Recall that two separate atoms have $$-1$$ hartree. Hence, the atoms form a bond when the spins are opposite, and they push each other away when the spins are the same.

The ground state of H<sub>2</sub> therefore has two electrons with opposite spins, and we place both in the same spatial orbital $$\phi$$. This choice is called restricted Hartree-Fock. In this case, the determinant factorizes:

$$\Psi = \phi(\mathbf{r}_1)\,\phi(\mathbf{r}_2) \times \frac{\uparrow\downarrow - \downarrow\uparrow}{\sqrt{2}}$$

The spin part carries the minus sign, and the positions are still independent, as in the simple product.

### The best single determinant

The structure of the wavefunction is now fixed, and what remains is to choose the orbitals. **Hartree-Fock theory** minimizes the energy over all single determinants. For molecules like H<sub>2</sub> or water, in which every orbital holds a pair of electrons, we can minimize with respect to each orbital while keeping the orbitals orthonormal. Recall that minimizing $$x^\top A x$$ subject to $$\lVert x\rVert = 1$$ gives the eigenvalue equation $$Ax = \lambda x$$. In the same way, we obtain an eigenvalue equation for one electron at a time:

> **Hartree-Fock equations.** With $$N/2$$ orbitals that hold two electrons each, and the density $$\rho(\mathbf{r}) = 2\sum_{j=1}^{N/2} \lvert\phi_j(\mathbf{r})\rvert^2$$,
>
> $$\Bigl[-\frac{1}{2}\nabla^2 + \shade{indigo}{v_{\text{ext}}(\mathbf{r})} + \shade{amber}{v_{\text{H}}(\mathbf{r})} - \shade{teal}{\hat{K}}\Bigr]\phi_i(\mathbf{r}) = \varepsilon_i\,\phi_i(\mathbf{r})$$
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

We cannot solve these equations in a single step, because the operator in the brackets depends on the orbitals that it determines. Instead, we guess the orbitals, build the operator, solve for new orbitals, and repeat until they stop changing. This is the **self-consistent field** (SCF) procedure. DFT uses the same loop, so we will watch it run there.

## Wavefunction Theory Beyond Hartree-Fock

### What a single determinant misses

How good is the best single determinant?
At the bond length of H<sub>2</sub>, Hartree-Fock recovers 97% of the total energy. That sounds good until we compare it with the quantity that chemists need. Only a small part of the total energy belongs to the bond. The exact bond energy is 109 kcal/mol, and Hartree-Fock gives 84.

The difference between the exact energy and the Hartree-Fock energy is called the **correlation energy**:

$$E_{\text{corr}} = E_{\text{exact}} - E_{\text{HF}} \leq 0$$

It is negative because of the variational principle, and it is about $$-25$$ kcal/mol here.

Where does it come from? This is the price of the product that we mentioned earlier. In Hartree-Fock, the positions of the two electrons in H<sub>2</sub> are independent. However, our measurements at the beginning of the post showed that the electrons avoid each other. To see what we are missing, let us place electron 1 at a fixed position and ask where electron 2 is. We stretch the bond to 1.6 Å, about twice its normal length, because the effect is then easier to see:

{% include animation.liquid path="assets/img/blog/qc_pair.webp" still="assets/img/blog/qc_pair-still.webp" alt="Three disks with two hydrogen atoms marked H and a rose bead that circles around them. The purple surface has peaks at the atoms. Left: two equal peaks that never change. Middle: a single tall peak that is always on the atom away from the bead. Right: two peaks, with the one away from the bead larger." caption="Where is electron 2 of H<sub>2</sub>, given electron 1? The disk is a plane through both protons (H). The rose bead is electron 1, which we place by hand. The height is the probability density of electron 2. Left: in the mean-field state, electron 2 ignores the bead. Middle: with equal spins, the determinant alone keeps them apart. Right: in the exact ground state, electrons with opposite spins also avoid each other, because they repel." %}

Each peak corresponds to the position of a proton. We are interested in how the relative heights of the two peaks change as we vary the position of the first electron.

For the product of two spatial orbitals in the left panel, the conditional density of the second electron is independent of the position of the first electron. By symmetry, the probability that the two electrons are on the same side of the molecule is 50%.

In the middle panel, we consider two electrons with the same spin. Even in the absence of electron-electron repulsion, the antisymmetry constraint makes it less likely to observe the two electrons close to each other.[^triplet] This is analogous to the two electrons in the box. The probability of observing both electrons on the same side is now only 7%.

Finally, the right panel shows the ground state of the stretched molecule. Although the electrons have opposite spins, their positions are correlated due to the electron-electron repulsion. In this case, the probability of observing both electrons on the same side is 25%. A single determinant cannot express this.

This limitation becomes more apparent when we increase the distance between the two atoms further. At a sufficiently large distance, the shared orbital is approximately an equal combination of the two atomic orbitals, $$\phi = (L + R)/\sqrt{2}$$. Substituting this expression into the product, we obtain

$$\begin{aligned} \phi(\mathbf{r}_1)\,\phi(\mathbf{r}_2) = \; & \frac{1}{2}\bigl[\note{gray}{L(\mathbf{r}_1)R(\mathbf{r}_2) + R(\mathbf{r}_1)L(\mathbf{r}_2)}{one electron on each atom}\bigr] \\[2.8em] + \; & \frac{1}{2}\bigl[\note{gray}{L(\mathbf{r}_1)L(\mathbf{r}_2) + R(\mathbf{r}_1)R(\mathbf{r}_2)}{both on the same atom}\bigr] \end{aligned}$$

Even in the limit of infinite separation, this approximation assigns a probability of 1/2 to the configurations in which both electrons occupy the same atom, i.e., H<sup>+</sup> and H<sup>−</sup>. This is costly. The energy of H<sup>+</sup> and H<sup>−</sup> together is about $$-0.53$$ hartree, compared to $$-1$$ hartree for two neutral atoms. In contrast, the exact ground state in this limit only contains the first term, which assigns one electron to each atom.

### Combining determinants

How can we remove the second term? The other state of the two protons helps, i.e., the one that changes sign halfway between them. At a large distance, it is approximately $$\phi' = (L - R)/\sqrt{2}$$. If we place both electrons in this orbital, the terms with one electron on each atom change their sign, and the others do not. Subtracting the two products leaves only what we want:

$$\phi(\mathbf{r}_1)\,\phi(\mathbf{r}_2) - \phi'(\mathbf{r}_1)\,\phi'(\mathbf{r}_2) = L(\mathbf{r}_1)R(\mathbf{r}_2) + R(\mathbf{r}_1)L(\mathbf{r}_2)$$

More accurate wavefunction methods extend this idea to many determinants $$\Phi_I$$, each built from a different choice of orbitals:

$$\Psi = \sum_I c_I\,\Phi_I$$

This is again a family of wavefunctions, now with the coefficients $$c_I$$ as parameters. If we include every possible choice from a given set of orbitals and minimize the energy, we obtain the best wavefunction that these orbitals can express. This is called full configuration interaction. It is feasible for H<sub>2</sub>, but the number of determinants grows exponentially with the size of the molecule.

Practical methods such as truncated configuration interaction, coupled cluster, and perturbation theory (MP2) differ in how they limit or approximate this sum. The widely trusted CCSD(T) costs $$O(N^7)$$, so doubling the molecule makes it 128 times more expensive. <span id="cite-szabo1996"></span>[Szabo & Ostlund (1996)](#ref-szabo1996) is the standard textbook for this route.

## Density Functional Theory

As we increase the number of determinants, the computational cost of representing the wavefunction increases rapidly. Can we avoid modeling the wavefunction altogether? Recall that the quantity visualized in the first figure was the electron density, which we can obtain by marginalizing out all but one electron and multiplying by the number of electrons.

> **Electron density.** The expected number of electrons per unit volume at $$\mathbf{r}$$ is
>
> $$\rho(\mathbf{r}) = N \int \lvert\Psi(\mathbf{r}, \mathbf{r}_2, \ldots, \mathbf{r}_N)\rvert^2\;d\mathbf{r}_2 \cdots d\mathbf{r}_N$$
>
> (with a sum over all spins). It is nonnegative and integrates to $$N$$.
{: .block-definition }

The density is a function in three dimensions, no matter how many electrons there are. The glass surfaces in the first animation show it for H<sub>2</sub>. With 100 grid points per dimension, it needs $$10^6$$ numbers for H<sub>2</sub> and also for water.

In general, we cannot recover a joint distribution from its marginals, so we would expect to lose information when we replace the wavefunction with the density. For the ground state, it is a proven result that we do not:

> **Foundations of DFT** (<span id="cite-hohenberg1964"></span>[Hohenberg & Kohn, 1964](#ref-hohenberg1964); <span id="cite-levy1979"></span>[Levy, 1979](#ref-levy1979)).
>
> 1. The ground-state density determines $$v_{\text{ext}}$$ up to a constant, and therefore, in principle, every property of the system.
> 2. There is a functional $$F[\rho]$$, the same for every system of electrons, such that the ground-state energy is
>
> $$E_0 = \min_\rho \Bigl\{\note{gray}{F[\rho]}{kinetic and repulsion} + \note{indigo}{\int \rho(\mathbf{r})\,v_{\text{ext}}(\mathbf{r})\,d\mathbf{r}}{pull of the nuclei}\Bigr\}$$
{: .block-lemma }

The first term is a **functional**, i.e., a map that takes a whole function as its input and returns a single number. Its input is a density $$\rho$$, and its output is the number $$\langle\hat{T}\rangle + \langle\hat{V}_{ee}\rangle$$, i.e., the kinetic energy and the repulsion of electrons with this density.[^lowest] The second term is the pull of the nuclei. It is also a single number for each density, and we can compute it directly from the formula above.

The functional $$F$$ does not depend on the nuclei, so the same $$F$$ works for H<sub>2</sub>, for water, and for a protein. If we knew it, we could find the ground-state energy of any molecule by minimizing over a function in three dimensions.

The catch is that the theorem only tells us that $$F$$ exists. No practical formula for it is known, so the accuracy of DFT depends on how well we can approximate it.

### Kohn-Sham density functional theory

To use DFT, we need a way to go from a density $$\rho$$ to the number $$F[\rho]$$. Its most difficult part is the kinetic energy $$\langle\hat{T}\rangle$$.

If we have the wavefunction, this number is easy to define. We apply the operator $$\hat{T}$$ to $$\Psi$$ and integrate, which measures how steep $$\Psi$$ is. If we only have the density, we cannot do this. The operator acts on the wavefunction, and the density does not tell us how steep the wavefunction was. For example, the traveling waves from the box all have the same flat density, but their kinetic energy $$\frac{1}{2}k^2$$ can take any positive value.

We would therefore need a formula that maps the density directly to the kinetic energy, and it would have to be very accurate. At the bond length of H<sub>2</sub>, the kinetic energy is about 1.17 hartree, or 737 kcal/mol. An error of only 1% would already be 7 kcal/mol, compared to a bond energy of 109 kcal/mol. <span id="cite-kohn1965"></span>[Kohn & Sham (1965)](#ref-kohn1965) found a way to compute most of this number without such a formula, by bringing back the orbitals.

Imagine electrons that do not repel each other but have the same density $$\rho$$ as the real ones. Their wavefunction is a single determinant, so we can compute their kinetic energy from the slopes of the orbitals. We call this number $$T_s[\rho]$$. In a system where every orbital holds two electrons,

$$\rho(\mathbf{r}) = 2\sum_{i=1}^{N/2} \lvert\phi_i(\mathbf{r})\rvert^2, \qquad T_s[\rho] = \sum_{i=1}^{N/2} \int \lvert\nabla\phi_i(\mathbf{r})\rvert^2\,d\mathbf{r}$$

(The factor 2 for the pair cancels the $$\frac{1}{2}$$ of the kinetic energy.) If several sets of orbitals give the same density, $$T_s$$ refers to the one with the lowest kinetic energy. The real electrons have the same density but a different wavefunction, so their kinetic energy is not exactly $$T_s$$. We can still use it to split the unknown functional:

> **Kohn-Sham decomposition.**
>
> $$F[\rho] = \note{gray}{T_s[\rho]}{kinetic} \;+\; \note{amber}{J[\rho]}{repulsion} \;+\; \note{teal}{E_{\text{xc}}[\rho]}{everything else}$$
>
> $$J[\rho] = \frac{1}{2}\iint \frac{\rho(\mathbf{r})\,\rho(\mathbf{r}')}{\lvert\mathbf{r} - \mathbf{r}'\rvert}\,d\mathbf{r}\,d\mathbf{r}'$$
>
> Each term is a number for a given density. $$T_s$$ is the kinetic energy of the imaginary electrons, $$J$$ is the repulsion of the average cloud, and $$E_{\text{xc}}$$ is everything else.
{: .block-definition }

This is still exact, because the **exchange-correlation functional** $$E_{\text{xc}}$$ is defined as whatever remains. It contains the exchange energy, the correlation energy, the correction for electrons repelling themselves in $$J$$, and the difference between the true kinetic energy and $$T_s$$. The point is that this remainder is small compared with the terms we can compute. It is similar to a residual connection: compute the bulk with a known formula and learn only the correction.

### One electron at a time, again

How do we find the orbitals? As in Hartree-Fock, we minimize the energy with respect to each orbital while keeping the orbitals orthonormal. This again gives an eigenvalue equation for one electron at a time (the derivation is in the appendix):

> **Kohn-Sham equations.**
>
> $$\Bigl[\note{gray}{-\frac{1}{2}\nabla^2}{kinetic} + \note{indigo}{v_{\text{ext}}(\mathbf{r})}{nuclei} + \note{amber}{v_{\text{H}}(\mathbf{r})}{repulsion} + \note{teal}{v_{\text{xc}}(\mathbf{r})}{exchange-correlation}\Bigr]\phi_i(\mathbf{r}) = \varepsilon_i\,\phi_i(\mathbf{r})$$
>
> $$v_{\text{xc}}(\mathbf{r}) = \frac{\delta E_{\text{xc}}}{\delta \rho(\mathbf{r})}$$
>
> The $$N/2$$ orbitals with the lowest $$\varepsilon_i$$ are filled with two electrons each.
{: .block-definition }

Where do the terms in the brackets come from? Each one is the derivative of one part of the energy, i.e., it tells us how that part changes when we change an orbital a little. The kinetic energy $$T_s$$ gives $$-\frac{1}{2}\nabla^2$$, as in the original Schrödinger equation. The other three parts depend on the orbitals only through the density, so each of them gives a potential. The potential at $$\mathbf{r}$$ is the change in energy, per added electron, when we add a small amount of density at that point. For the pull of the nuclei $$\int \rho\,v_{\text{ext}}\,d\mathbf{r}$$, this is $$v_{\text{ext}}(\mathbf{r})$$ itself. For the repulsion $$J$$, it is the Hartree potential $$v_{\text{H}}$$ from before. For $$E_{\text{xc}}$$, we call it $$v_{\text{xc}}$$. The symbol $$\delta/\delta\rho(\mathbf{r})$$ stands for this kind of derivative. If we store the density on a grid, it is the gradient with respect to the value at one grid point, divided by the volume of a grid cell.

Together, the three potentials act like a single one, $$v_{\text{KS}} = v_{\text{ext}} + v_{\text{H}} + v_{\text{xc}}$$, in which the imaginary electrons move without repelling each other.

For H<sub>2</sub> there is one orbital with two electrons. This is the problem of one electron around two protons again, with a corrected potential. The correction stands for the other electron:

{% include figure.liquid loading="lazy" path="assets/img/blog/qc_potential.svg" class="img-fluid" zoomable=true alt="Left: along the bond, the potential of the nuclei has two deep wells, the repulsion from the density is a broad positive hill, and the exchange-correlation potential is a shallow negative dip. Right: their sum has two narrower wells, and the density sits on a horizontal line at the orbital energy." caption="The potential that an electron feels in Kohn-Sham H<sub>2</sub>, along the line through both protons (H). (a) The three parts of \(v_{\text{KS}}\). (b) Their sum (purple), next to the bare pull of the protons (faint blue). The rose line is the energy \(\varepsilon_1\) of the occupied orbital, and the shape on top is the density of the two electrons (not to scale)." %}

Read the plot as a walk along the bond. The height is the potential energy of one electron placed at that point. It is the same for both electrons, because they share one orbital and differ only in spin. The blue curve in (a) is the pull of the protons. If it were the only one, we would be back at the single electron from before, with its purple and teal states. The amber curve is the push from the electron cloud, which is strongest in the middle of the molecule. The cloud contains both electrons, so it also includes the push of an electron on itself. The teal curve takes this part away again, together with the other corrections.

At the midpoint of the bond the three values are $$-2.86$$, $$+1.93$$, and $$-0.70$$ hartree. Their sum is $$-1.63$$, which is the top of the small purple bump in (b). The wells are still at the protons, but they are narrower than without the second electron. The orbital energy therefore rises from $$-1.28$$ to $$-0.38$$ hartree. The density in rose has its peaks at the two protons, where the potential is lowest.

The resulting equation is similar to the Hartree-Fock equation, with $$-\hat{K}$$ replaced by $$v_{\text{xc}}$$. However, the approximations we make in the two methods are quite different. In Hartree-Fock, we restrict the family of wavefunctions to Slater determinants and evaluate the energy using the original Hamiltonian. In Kohn-Sham DFT, we would obtain the exact ground-state energy and density if we knew $$E_{\text{xc}}$$. In practice, we approximate this functional, in which case the resulting energy can also be lower than the true ground-state energy.

Since the equations look so similar, it is tempting to interpret the Kohn-Sham orbitals as in Hartree-Fock. However, they belong to the imaginary electrons, so their determinant is not the wavefunction of the molecule. And the energies $$\varepsilon_i$$ do not add up to the total energy, because $$v_{\text{H}}$$ counts the repulsion of each pair twice. The appendix has the correct sum.

### Approximating the remainder

Only $$E_{\text{xc}}[\rho]$$ is left, and finding it is much like a machine learning problem. We need a function that takes a density and returns a number. We choose a form with a few constants $$\theta$$ and fit them to accurate reference data, so that the error is small. A typical form computes a value from the density around each point and adds up the results:

$$E_{\text{xc}}^{\theta}[\rho] = \int \rho(\mathbf{r})\;\epsilon_{\theta}\bigl(\rho(\mathbf{r}), \lvert\nabla\rho(\mathbf{r})\rvert, \ldots\bigr)\,d\mathbf{r}$$

The common functionals differ in their input features and in how the constants are chosen. The local density approximation (LDA) only uses the value $$\rho(\mathbf{r})$$, and its constants are fitted to accurate simulations of electrons with a uniform density. B3LYP also uses the slope $$\lvert\nabla\rho\rvert$$ and some of the exchange $$\hat{K}$$ from Hartree-Fock, and the constants that mix these parts were fitted to measured energies of small molecules. PBE, which we use below, takes the value and the slope. It is an exception to the analogy, since its constants are not fitted to molecules but follow from known properties of the exact functional. In ML terms, it relies on inductive bias instead of data.

As in ML, richer features do not guarantee a smaller error on a new molecule. <span id="cite-perdew2001"></span>[Perdew & Schmidt (2001)](#ref-perdew2001) give an overview of the possible features, known as Jacob's Ladder. In practice, the densities of the spin-up and spin-down electrons are two separate inputs, since only electrons with the same spin are kept apart by antisymmetry. We omit this from the notation, but it will matter in the example below.

### The same molecule, three answers

Now we can return to the first figure. We repeat the same experiment with each method: hold the two protons at a distance $$R$$, solve for the electrons, and write down the energy. The purple curve is the one from the introduction:

{% include figure.liquid loading="lazy" path="assets/img/blog/qc_curves.svg" class="img-fluid" zoomable=true alt="Left: energy curves of the hydrogen molecule from 0.4 to 4 angstrom. All have a well near 0.74 angstrom. At large distance the exact curve goes to zero, PBE ends near 48, and Hartree-Fock ends near 131 kcal/mol. Right: near the minimum, PBE lies close to the exact curve and Hartree-Fock lies well above." caption="The energy of H<sub>2</sub> relative to two separate atoms, each computed with the same method. (a) Near the minimum all curves have the right shape. When the bond is stretched, both approximations fail to reach zero. (b) The depths are 109 (exact), 105 (PBE), and 84 kcal/mol (Hartree-Fock)." %}

Consider the region near the minimum in panel (b). All three methods predict similar equilibrium bond lengths. However, the errors in the bond energy are approximately 4 kcal/mol for PBE and 25 kcal/mol for Hartree-Fock. The fact that we can obtain a significantly more accurate estimate at a comparable computational cost in this example illustrates the appeal of DFT.

What happens when we stretch the bond? At 4 Å, the energy relative to two isolated hydrogen atoms should be close to zero. In panel (a), both Hartree-Fock and PBE significantly overestimate this energy. We have already seen why restricted Hartree-Fock fails in this case. It assigns half of the probability to configurations where both electrons occupy the same atom.

The failure of PBE is more subtle. The density of the stretched molecule is close to the sum of the densities of two neutral atoms, so why is the energy not the sum of their energies? The answer lies in the spin. An isolated hydrogen atom has one electron, whose spin is, e.g., up. In our calculation, the two electrons with opposite spins share a single orbital, so each atom carries half of a spin-up electron and half of a spin-down electron.

PBE only sees these two densities near each point. It does not know that whenever one electron is at this atom, the other is at the other atom. As a result, it assigns a higher energy to the two halves than to a single electron. The difference is 26 kcal/mol for each atom, i.e., 52 kcal/mol for both, and this is what the PBE curve approaches as we stretch the bond further. The exact functional would assign the same energy to both cases. This is a well-studied problem in the context of bond breaking (<span id="cite-cohen2008"></span>[Cohen et al., 2008](#ref-cohen2008)).[^unrestricted]

The gap between the PBE curve and the exact one is also relevant when training ML models on DFT calculations. Even if we have infinitely many training examples and perfectly reproduce the DFT energy (teal), we would still have the error due to the choice of the functional relative to the reference energy (purple).

## Implementing Kohn-Sham DFT

### From functions to matrices

To obtain the PBE curve, we have to solve the Kohn-Sham equations on a computer, which cannot store an arbitrary function $$\phi_i(\mathbf{r})$$. We therefore write each orbital as a combination of $$K$$ fixed functions $$\chi_\mu$$, usually Gaussians centered on the atoms:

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

We can check the first row by hand. With the rounded numbers in the figure, the left side gives $$-0.304$$. The right side gives $$0.794 \times (-0.38) = -0.302$$, and the small difference is due to rounding. The number $$-0.38$$ is the orbital energy $$\varepsilon_1$$, which we saw as the rose line of the potential figure.

Two things in this equation need an explanation. Why does the matrix $$\mathbf{S}$$ appear, and what does it mean to solve the equation?

### Why the overlap is a matrix

The four functions sit close to each other, so they are not independent building blocks. Two of them can be large at the same place, and $$S_{\nu\mu} = \int \chi_\nu\,\chi_\mu\,d\mathbf{r}$$ measures by how much. This is a property of a pair of functions, not of a single one. With four functions there are $$4 \times 4$$ pairs, which form a matrix:

{% include figure.liquid loading="lazy" path="assets/img/blog/qc_overlap.svg" class="img-fluid" zoomable=true alt="Left: a four-by-four grid of purple clouds. Each cell is the product of the function shown at the left of its row and the function shown above its column, with its overlap as a number, from 0.45 to 1. Right: two bars for the total probability. The diagonal alone reaches 0.36, and all pairs together reach 1." caption="The overlap matrix \(\mathbf{S}\) of the four functions. (a) Each cell shows the product of the function at the left of its row and the function above its column, seen from the side of the molecule. The two dots are the protons. The number is the integral of the product over all space. (b) The total probability of finding an electron of the occupied orbital, computed from the diagonal of \(\mathbf{S}\) only and from all pairs." %}

On the diagonal, each function is multiplied by itself. These entries are 1 because the functions are normalized. Away from the diagonal, the product is large only where both functions are large. The two narrow functions on different atoms overlap by 0.45, in the region between the protons. The two wide functions reach far beyond their own atoms, so they are almost the same function and overlap by 0.85.

Why is a vector with one number per function not enough? Let us compute the probability of finding an electron of the orbital $$\phi = \sum_\mu C_\mu\,\chi_\mu$$ anywhere, which has to be 1:

$$\int \phi(\mathbf{r})^2\,d\mathbf{r} = \sum_{\nu\mu} C_\nu\,C_\mu\,S_{\nu\mu} = 1$$

Squaring the sum gives a term for every pair of functions. If we only keep the four diagonal terms, we obtain 0.36, as shown in panel (b). The remaining 0.64 come from the pairs. This is the interference from the beginning of the post: the waves add before they are squared. A vector would be enough only if the functions did not overlap. In ML terms, $$\mathbf{S}$$ is the Gram matrix of the basis functions.

### Why we need to diagonalize

The matrix $$\mathbf{F}$$ is called the **Fock matrix**, or the Hamiltonian matrix in the ML literature. It also has one entry per pair. If $$F_{\nu\mu}$$ is not zero for two different functions, the energy depends on how we combine them, so we cannot decide for each function separately whether to put an electron there. All four functions have to be considered together.

It would be much easier if every function stood on its own. Then each one would have an energy, and we would fill the lowest ones with electrons. We are free to choose the functions, since any four independent combinations of the original ones describe the same orbitals. Can we find combinations that do not overlap and are not coupled by $$\mathbf{F}$$?

Let us first try this with only two functions, one per atom. On each atom, we add the narrow and the wide function with the coefficients from above and normalize the sum. Two functions are easy to draw, since each one becomes an arrow of length one in a plane. The cosine of the angle between two arrows is the overlap of the two functions, so arrows at a right angle do not overlap. Every direction in the plane is a normalized combination of the two functions, and it has an energy, which we show as the color of a ring:

{% include animation.liquid path="assets/img/blog/qc_arrows.webp" still="assets/img/blog/qc_arrows-still.webp" alt="Two arrows inside a ring, with the functions they stand for and the two-by-two matrices S and F. The arrows start 48 degrees apart, open to 90 degrees while the off-diagonal entries of S become zero, and then rotate until they point at the lowest and the highest energy while the off-diagonal entries of F become zero. The diagonal of F ends at minus 0.38 and 0.35." caption="Two functions of H<sub>2</sub>, one on the left atom (teal, 1) and one on the right atom (amber, 2). Left: each function as an arrow. A darker ring means a lower energy, and opposite directions have the same energy because they differ only by a sign. Middle: the functions along the bond, with the protons as dots. Right: the matrices \(\mathbf{S}\) and \(\mathbf{F}\) for the current functions, in hartree for \(\mathbf{F}\)." %}

At first, the arrows are $$48^\circ$$ apart, since the overlap is $$0.67$$. We then open them until they form a right angle. This removes the overlap, and $$\mathbf{S}$$ becomes the identity. The two functions still have the same energy and are coupled by $$-0.37$$. Finally, we rotate both arrows together. They remain at a right angle, so $$\mathbf{S}$$ does not change. When one of them points at the lowest energy, the other one points at the highest, and the coupling disappears. The first arrow is now the sum of the two functions, with the energy $$-0.38$$ that we found above. The second is their difference, with the energy $$0.35$$.

With all four functions, we have four arrows in four dimensions. We cannot draw them, but the same two steps work. The next figure shows the functions themselves:

{% include animation.liquid path="assets/img/blog/qc_mixing.webp" still="assets/img/blog/qc_mixing-still.webp" alt="Top: four surfaces around the two protons. They start as a narrow peak and a wide hill on each atom, in teal and amber. They first change slightly, and then turn into four purple waves that extend over both atoms. Below: the matrices S and F with their numbers. First all off-diagonal entries of S become zero, and then those of F. The diagonal of F ends at minus 0.38, 0.08, 0.55, and 1.06." caption="Four basis functions of H<sub>2</sub> turn into orbitals. Top: the current functions in a plane through both protons (dark), with the front half cut away. The thin line marks zero. They start on the left atom (teal) and the right atom (amber). Bottom: the matrices \(\mathbf{S}\) and \(\mathbf{F}\) for these functions, with rows and columns numbered as above. At the end, the numbers on the diagonal of \(\mathbf{F}\) are the orbital energies in hartree." %}

At the start, all entries of both matrices are different from zero. In the second step, we mix the functions just enough to remove the overlaps, so $$\mathbf{S}$$ becomes the identity. The narrow functions still look like peaks on one atom, but they now become slightly negative near the other one. The wide functions get a dip at their own proton, where they would overlap with the narrow ones. However, $$\mathbf{F}$$ still couples the functions.

In the third step, we rotate the four functions among themselves. A rotation does not create any overlap, so $$\mathbf{S}$$ stays the identity. We choose the one that removes all off-diagonal entries of $$\mathbf{F}$$. This is what it means to diagonalize $$\mathbf{F}$$, and the resulting functions are the orbitals. None of them belongs to a single atom anymore. The first one has the energy $$-0.38$$ hartree and is the orbital we saw above, so both electrons go there. The second one changes its sign halfway between the protons, like the teal state from before. It stays empty, and so do the other two.

We can write the result as two equations, where the columns of $$\mathbf{C}$$ contain the coefficients of the four orbitals:

$$\mathbf{C}^\top\mathbf{S}\,\mathbf{C} = \mathbf{I}, \qquad \mathbf{C}^\top\mathbf{F}\,\mathbf{C} = \boldsymbol{\varepsilon}$$

Together they are equivalent to $$\mathbf{F}\mathbf{C} = \mathbf{S}\mathbf{C}\boldsymbol{\varepsilon}$$. This is called a *generalized* eigenvalue problem because of the matrix $$\mathbf{S}$$. Standard libraries solve it in one call.

### From orbitals back to the density

Apart from $$T_s$$, every term of the energy is computed from the density, so we have to go back from the orbitals to the density. For $$N$$ electrons, we fill the orbitals with the $$N/2$$ lowest energies. Their coefficients form the occupied block $$\mathbf{C}_{\text{occ}} \in \mathbb{R}^{K \times N/2}$$ of $$\mathbf{C}$$, which for H<sub>2</sub> is a single column. They define the density matrix $$\mathbf{P}$$ and the density:

$$\mathbf{P} = 2\,\mathbf{C}_{\text{occ}}\mathbf{C}_{\text{occ}}^\top, \qquad \rho(\mathbf{r}) = \sum_{\mu\nu} P_{\mu\nu}\,\chi_\mu(\mathbf{r})\,\chi_\nu(\mathbf{r})$$

This is where we gain compared to storing the wavefunction. Solving the matrix equation costs $$O(K^3)$$, and $$K$$ grows in proportion to the number of atoms, whereas the wavefunction on a grid needed $$G^{3N}$$ values.

### The self-consistent field loop

So far, we have treated the matrix $$\mathbf{F}$$ as given. However, it depends on the electron density through $$v_{\text{H}}$$ and $$v_{\text{xc}}$$, and we need the solutions of the eigenvalue problem for $$\mathbf{F}$$ to compute the electron density. As in Hartree-Fock, this naturally leads to a fixed-point iteration, the **self-consistent field (SCF) method**. Given an initial density, we construct $$\mathbf{F}$$, solve the generalized eigenvalue problem, and compute a new density from the occupied orbitals.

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

**The functional.** We described the choice of $$E_{\text{xc}}[\rho]$$ as fitting a few constants to data. We can go further and replace the formula by a neural network, train it on accurate wavefunction calculations, and then use it in the ordinary SCF loop.

**The converged solution.** The SCF loop maps atoms to a fixed point, and a network can learn this map directly. GPWNO, from our group (<span id="cite-kim2024"></span>[Kim & Ahn, 2024](#ref-kim2024)), predicts the density $$\rho(\mathbf{r})$$. QHFlow, also from our group (<span id="cite-kim2025"></span>[Kim et al., 2025](#ref-kim2025)), predicts the matrix $$\mathbf{F}$$ with equivariant flow matching. From a good $$\mathbf{F}$$, a single eigenvalue problem gives the orbitals and the density. The matrix also changes in a known way when the molecule rotates, which is why these models use the tools from the post on <a href="/blog/2026/spherical-equivariant-layers/">spherical equivariant layers</a>.

**The surface.** A machine-learning force field skips the electrons and predicts $$E(\mathbf{R}_1, \ldots, \mathbf{R}_M)$$ and its slopes. It is the fastest option, and it returns the least information.

The distinction between the first two and the last two approaches is worth mentioning. In the former, we aim to improve the approximation of the underlying quantum mechanical problem. In the latter, we typically aim to reproduce a given level of theory at a lower computational cost. For example, a low test error on a DFT dataset measures how well we reproduce the teal curve, while the discrepancy between the teal and purple curves remains.

## Appendix

### The Kohn-Sham equations from the orbitals

We minimize the energy with respect to the orbitals, which is also close to what a program does. The energy is

$$E[\{\phi_i\}] = \sum_{i=1}^{N/2}\int \lvert\nabla\phi_i\rvert^2\,d\mathbf{r} + J[\rho] + E_{\text{xc}}[\rho] + \int \rho\,v_{\text{ext}}\,d\mathbf{r}, \qquad \rho = 2\sum_{i=1}^{N/2} \lvert\phi_i\rvert^2$$

and we minimize it subject to $$\int \phi_i^*\phi_j\,d\mathbf{r} = \delta_{ij}$$, with Lagrange multipliers $$2\lambda_{ij}$$. Treat $$\phi_i^*$$ as independent of $$\phi_i$$. After integration by parts, the kinetic term contributes $$-\nabla^2\phi_i$$. The other terms depend on the orbitals only through $$\rho$$, and $$\partial\rho/\partial\phi_i^* = 2\phi_i$$, so we can use the chain rule. The derivative of $$J$$ with respect to $$\rho$$ is $$v_{\text{H}}$$, where the $$\frac{1}{2}$$ disappears because $$\rho$$ appears twice. This gives

$$-\nabla^2\phi_i + 2\,\bigl[v_{\text{H}} + v_{\text{xc}} + v_{\text{ext}}\bigr]\phi_i = 2\sum_j \lambda_{ij}\,\phi_j$$

Divide by 2. The matrix $$\lambda$$ is Hermitian, and the energy does not change when the occupied orbitals are rotated among themselves by a unitary matrix. Choosing the rotation that diagonalizes $$\lambda$$ gives the Kohn-Sham equations with $$\varepsilon_i$$ on the diagonal. We assume here that independent electrons can reproduce the density of the real ones, which is not guaranteed for every density. The derivation also assumes that $$E_{\text{xc}}$$ depends on the orbitals only through $$\rho$$. For meta-GGA and hybrid functionals the last step of the chain rule is different, and $$v_{\text{xc}}$$ becomes an operator.

### Orbital energies and the total energy

The main text noted that the orbital energies do not add up to the total energy. To find the correct sum, multiply each Kohn-Sham equation by $$2\phi_i^*$$, integrate, and sum over the occupied orbitals. The Hartree potential contributes $$\int \rho\,v_{\text{H}}\,d\mathbf{r} = 2J$$, which is twice its share of the energy. Correcting this and the exchange-correlation term gives

$$E_{\text{elec}} = 2\sum_{i=1}^{N/2} \varepsilon_i - J[\rho] + E_{\text{xc}}[\rho] - \int \rho(\mathbf{r})\,v_{\text{xc}}(\mathbf{r})\,d\mathbf{r}$$

The nuclear repulsion is added to obtain the potential energy surface.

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

---

[^spin]: Each electron also has a spin, which we introduce together with the Schrödinger equation. $$\Psi$$ can be complex in general, but for a molecule without a magnetic field the ground state can be chosen real.

[^peak]: In the figure, both are the exact wave of a single hydrogen atom, $$e^{-r}/\sqrt{\pi}$$, where $$r$$ is the distance from the proton in units of 0.53 Å. We will see in the next section why it has this shape. For an electron shared by two protons, combining these two waves is an approximation. The exact waves look similar and appear later in the post.

[^timescales]: The first number follows from the second derivative of the energy curve at its minimum and the mass of the protons. The second is $$2\pi\hbar/\Delta E$$, where $$\Delta E = 12.7$$ eV is the energy difference between the ground state and the first excited state that such a push can reach. A mixture of these two states moves back and forth with this period.

[^atomicunits]: Atomic units set $$\hbar = m_e = e = 4\pi\epsilon_0 = 1$$, which removes the constants from the equations. Energies are in hartree (1 hartree ≈ 27.2 eV ≈ 627.5 kcal/mol) and distances in bohr (1 bohr ≈ 0.529 Å).

[^lowest]: Many wavefunctions can have the same density. $$F[\rho]$$ is the lowest value of $$\langle\hat{T}\rangle + \langle\hat{V}_{ee}\rangle$$ among them.

[^triplet]: The middle panel shows another state of the molecule, the lowest one in which both electrons have the same spin (the triplet). By the exclusion principle they need two different spatial orbitals, and the wavefunction of the positions is $$[\phi_1(\mathbf{r}_1)\phi_2(\mathbf{r}_2) - \phi_2(\mathbf{r}_1)\phi_1(\mathbf{r}_2)]/\sqrt{2}$$. The orbitals come from a Hartree-Fock calculation.

[^unrestricted]: One can lower these energies by giving the two spins different orbitals (an unrestricted calculation). The energy at large distance then becomes correct for H<sub>2</sub>, but the state has spin up on one atom and spin down on the other, and the true ground state does not have this pattern.
