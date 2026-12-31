---
layout: post
title: "From Atoms to Temperature: Ensembles for ML Researchers"
date: 2026-03-14
last_updated: 2026-12-31
description: "How temperature, pressure, entropy, and free energy arise from atoms, and what this means for generative models trained on molecular simulations."
post_type: tutorial
selected: true
authors: ["Sungsoo Ahn"]
order: 1
series: stochastic-generative-models
series_title: "Stochastic Processes and Generative Models"
series_description: "A reading path from stochastic dynamics to statistical mechanics, path measures, and generative modeling."
series_order: 2
categories: [molecular-science]
tags: [statistical-mechanics, molecular-dynamics, monte-carlo]
toc:
  sidebar: left
related_posts: false
---

<p style="color: #666; font-size: 0.9em; margin-bottom: 1.5em;">
<em>Note: I wrote this post for ML researchers who meet terms like NVT and NPT in papers on molecular simulation. It assumes probability and calculus, and no thermodynamics. It complements my posts on <a href="/blog/2026/fokker-planck-equation/">the Fokker-Planck equation</a> and <a href="/blog/2026/path-measures-generative-models/">Jarzynski's equality</a>. Corrections are welcome.</em>
</p>

## Introduction

Suppose that we want to model the world as a collection of atoms. In principle, we know how to do this. Given the forces between the atoms, Newton's equations of motion tell us how each of them moves. The problem is that there are too many atoms. A single glass of water contains about $$10^{25}$$ of them, so we cannot even store their positions, let alone simulate their motion. The glass is also in contact with the table and the air, which consist of even more atoms.

We therefore need to separate the world into two parts. We draw a boundary around a small system, e.g., a protein and the water near it, and keep track of every atom inside. We cannot do the same for the atoms outside. However, we cannot ignore them either, since they heat or cool the system and push on it. Instead, we summarize their effect at the boundary by a few numbers, such as a temperature and a pressure. The following figure illustrates this for a small protein in water.

{% include animation.liquid path="assets/img/blog/ens_separation.webp" still="assets/img/blog/ens_separation-still.webp" alt="A purple protein surrounded by a sea of water molecules that fills the whole picture. A box then appears around the protein and the water near it. The water outside fades away and is replaced by the labels temperature, 300 K, with arrows in and out of the box, and pressure, 1 bar, with arrows pushing on the box." caption="Separating a small system from the world. Inside the box, we keep every atom of the protein and the water. Outside, we keep only a temperature, which describes the exchange of energy (amber arrows), and a pressure, which describes the push on the boundary (teal arrows). The protein is protein G (PDB 1PGB). The water is placed at random for illustration, and only a fraction of it is drawn." %}

If you work on generative models for molecular systems, you might have seen the result of this separation in the description of a dataset. For example, what does it mean to sample molecular configurations at a temperature of 300 K and a pressure of 1 bar? The 3D coordinates in the dataset describe the atoms inside the boundary, while the two numbers describe the surroundings. Terms such as NVT and NPT specify which quantities are held fixed for the system.

But how can a few numbers replace so many atoms? To see this, let us look at a boundary up close, namely one wall of a box containing an ideal gas, i.e., a gas whose atoms do not interact with each other. The force exerted on the wall by an individual atom varies significantly over time, yet the pressure from all the atoms together is almost constant. To describe how the gas pushes on the wall, we do not need to know what each atom is doing.

{% include animation.liquid path="assets/img/blog/ens_pressure.webp" still="assets/img/blog/ens_pressure-still.webp" alt="Left: a glass box of small moving atoms with a teal wall on the right. Top right: separate spikes, one for each atom that hits the wall. Bottom right: the average push per area, which jumps at first and then settles near a dashed line." caption="One box, two descriptions. Atoms are colored by kinetic energy, from purple (slow) to amber (fast). Top: the kick from each atom that hits the teal wall. Bottom: the average push per unit area so far. With 150 atoms it still wobbles around the value \(Nk_BT/V\), which we will derive below for \(N\) atoms in a volume \(V\) at temperature \(T\). With \(10^{23}\) atoms, the wobble would be far too small to notice." %}

The positions and velocities of the individual atoms constitute a **microscopic** description of the system, whereas quantities such as pressure and temperature constitute a **macroscopic** description. Statistical mechanics relates the two by considering a probability distribution over the microscopic states.

In this post, I will explain how this distribution is determined by the macroscopic quantities we fix, and how we can sample from the resulting distribution using molecular simulation. For more details, I would recommend <span id="cite-frenkel2001"></span>[Frenkel and Smit (2001)](#ref-frenkel2001) and <span id="cite-tuckerman2010"></span>[Tuckerman (2010)](#ref-tuckerman2010).

## Microscopic and Macroscopic Descriptions

Let us first make the two descriptions precise. A **microstate** is everything about the atoms at one instant: the positions $$\mathbf{r}$$ and velocities $$\mathbf{v}$$ of all $$N$$ atoms. We write $$\mathbf{x} = (\mathbf{r},\mathbf{v})$$. Its energy is kinetic plus potential:

$$H(\mathbf{x}) = \note{gray}{\sum_{i=1}^{N}\frac{1}{2}m_i\lVert\mathbf{v}_i\rVert^2}{kinetic} + \note{gray}{U(\mathbf{r})}{potential}$$

The potential energy $$U$$ accounts for the interactions between the atoms, including the bonded and electrostatic interactions. Given the potential energy function, we can compute the force on each atom by taking its negative gradient and simulate the system using Newton's equations of motion.

$$\frac{d\mathbf{r}_i}{dt} = \mathbf{v}_i, \qquad m_i\frac{d\mathbf{v}_i}{dt} = \mathbf{F}_i = -\nabla_{\mathbf{r}_i}U(\mathbf{r})$$

Note that the kinetic and potential energies can change along the trajectory, while their sum $$H$$ is conserved.

In contrast, a **macrostate** is what we can control or measure from outside: a few numbers such as the energy $$E$$, the volume $$V$$, and the atom count $$N$$. One macrostate is compatible with an enormous number of microstates, and the atoms run through them far too quickly for us to follow.

## From Atoms to Macroscopic Quantities

We want to describe the surroundings of our small system by numbers such as a temperature and a pressure, so we first need to know what these numbers say about the atoms. How do we obtain a macroscopic quantity from the microstates? In this section, we answer this question for the pressure, the entropy, the temperature, and the chemical potential, one at a time. We start with the pressure since we have already seen it in the introduction.

### Pressure: the average push on a wall

Let us compute the push of the gas on the wall. Consider a single atom that bounces between two walls a distance $$\ell$$ apart, with velocity $$v_x$$ in this direction. Each hit on the right wall transfers momentum $$2m\lvert v_x\rvert$$, and hits are separated by a time $$2\ell/\lvert v_x\rvert$$. The average force is their ratio, $$mv_x^2/\ell$$.

{% include animation.liquid path="assets/img/blog/ens_one_atom.webp" still="assets/img/blog/ens_one_atom-still.webp" alt="Two boxes, each with one atom that bounces between the left and right walls. The atom in the bottom box moves twice as fast. To the right, bars show the push on the right wall over time. The bars of the fast atom are twice as tall and come twice as often. A teal line marks the average push, which is four times higher for the fast atom." caption="One atom with speed \(v\) (top) and one with speed \(2v\) (bottom). Each bar is one kick on the teal wall, drawn with a short duration so that its area is the transferred momentum. The teal line is the average force. The shaded area below it equals the total area of the bars." loading="lazy" %}

The figure explains why the velocity appears squared. An atom that is twice as fast kicks twice as hard, and it also comes back twice as often. Its average push is therefore four times as large.

Summing over the atoms and dividing by the wall area gives the pressure.

$$P = \frac{1}{V}\sum_{i=1}^{N} m\,v_{i,x}^2$$

We have expressed the pressure in terms of the velocities of the individual atoms. Here, we assumed an ideal gas. For interacting particles, we need an additional term accounting for the interatomic forces, called the virial.

This expression also gives us a first idea of what temperature is. Experiments on dilute gases show that $$PV = Nk_BT$$, which is called the ideal gas law. Here, $$k_B$$ is Boltzmann's constant, which converts temperature to energy units. Comparing the two expressions, the average of $$mv_x^2$$ must be $$k_BT$$. Each direction of motion then carries kinetic energy $$\frac{1}{2}k_BT$$ on average, so **temperature measures how vigorously the atoms move**.

However, this argument relies on the ideal gas law. How do we define the temperature of a system in general, e.g., a crystal? In particular, why should a gas and a crystal in thermal equilibrium have the same temperature?

### Entropy: the number of microstates

Two objects have the same temperature when no heat flows between them after we bring them into contact. To see what this means for the atoms, we need to know how two systems share their energy. Let us first describe a single box that is isolated from everything else. Its volume and its atoms are fixed, and Newton's equations conserve its energy. So the only microstates it can visit are those with the same $$E$$, $$V$$, and $$N$$. Let $$\Omega(E,V,N)$$ be their number.[^count]

As a toy example, suppose that the box contains three atoms and that energy comes in units, so that we can list all the microstates. How many ways are there to distribute the energy over the atoms?

{% include figure.liquid loading="lazy" path="assets/img/blog/ens_entropy.svg" alt="Three rows of small tiles. Each tile shows three atoms with stacks of energy units above them. The row for one unit of energy has 3 tiles, the row for two units has 6, and the row for three units has 10. The logarithms 1.10, 1.79, and 2.30 are listed on the right." class="img-fluid rounded" zoomable=true caption="All microstates of three atoms (purple dots) that share one, two, or three units of energy (amber blocks). Each tile is one microstate, and each row is one macrostate." %}

There are 3, 6, and 10 microstates for one, two, and three units of energy, respectively. We wanted to know how two systems share their energy, so now consider two such boxes, one with a single unit of energy and one with three units. Each microstate of the first can be combined with each microstate of the second, so together they have $$3 \times 10 = 30$$ microstates. It is convenient to take the logarithm, which turns the product into a sum, $$1.10 + 2.30 = 3.40$$. This is the entropy:

> **Boltzmann's entropy.**
>
> $$S = k_B\ln\Omega(E,V,N)$$
{: .block-definition }

Note how this differs from the energy. We can pick any tile in the figure and read off its energy by counting the blocks. However, we cannot read off its entropy, since the entropy is the logarithm of the number of tiles in the row. In other words, the energy is a property of a microstate, whereas the entropy is a property of the whole set of microstates.

So far, we have only counted the microstates. To say which of them we will observe, we need the basic assumption of statistical mechanics: an isolated box in equilibrium is equally likely to be in any of its $$\Omega$$ microstates. All the results below follow from this assumption.

### Temperature: how fast entropy grows with energy

Put two boxes in contact so that they can exchange energy, while the total stays fixed. If the first has energy $$E_1$$, the number of joint microstates is $$\Omega_1(E_1)\,\Omega_2(E-E_1)$$. Since all of them are equally likely, this product tells us how likely each split of the energy is.

For large systems, the splits we observe are concentrated around the one with the largest product. For example, we will see below that the number of microstates of an ideal gas of $$N$$ atoms grows as $$E^{3N/2}$$. For two such gases, a 55 : 45 split has $$(4 \times 0.55 \times 0.45)^{3N/2} = 0.99^{3N/2}$$ times as many microstates as an equal split. This ratio is 0.22 for 100 atoms, but only about $$10^{-65}$$ for 10,000 atoms. To find the split we will observe, we can therefore maximize the product. Setting the derivative of its logarithm to zero gives

$$\frac{\partial\ln\Omega_1}{\partial E_1} = \frac{\partial\ln\Omega_2}{\partial E_2}$$

So there is a quantity that becomes equal when energy can flow. In the laboratory, the quantity with this property is temperature. We therefore define it by this slope. The slope is large when a little energy opens up many new microstates, in which case the system tends to take up energy. This is how a cold system behaves, so the slope should correspond to the inverse of the temperature:

$$\beta = \frac{1}{k_BT} = \frac{\partial\ln\Omega}{\partial E}$$

{% include animation.liquid path="assets/img/blog/ens_temperature.webp" still="assets/img/blog/ens_temperature-still.webp" alt="Left: two boxes of gas in contact, a small hot one and a large cold one. An arrow shows energy flowing from the hot box to the cold one until their beta values agree. Right: the curve of ln Omega 1 rises with the energy of box 1 and the curve of ln Omega 2 falls. Short black lines mark their slopes. Below, the sum of the two curves has a peak, where the moving point stops." caption="Two ideal gases with 100 atoms (box 1) and 200 atoms (box 2) that share a fixed energy \(E\). The horizontal axis is the energy of box 1. The black lines show the slopes of the two curves, which are \(\beta_1\) and \(-\beta_2\). Energy is measured in units of the final \(k_BT\). Fewer atoms are drawn, and the energy moves from box 1 to box 2 at a rate chosen for illustration." loading="lazy" %}

In the figure, box 1 initially has 72% of the energy but only a third of the atoms, so it is hot. If it gives one unit of energy to box 2, $$\ln\Omega_1$$ decreases by about 0.46, while $$\ln\Omega_2$$ increases by about 2.38. The number of joint microstates grows, so this is the direction in which we will observe the energy flow. The flow stops when the loss equals the gain, i.e., when the two slopes agree. This is the peak of the teal curve, where the atoms in both boxes have the same energy on average.

Note that $$\beta$$ measures the *relative* increase in the number of accessible microstates per unit increase in energy. Transferring a small amount of energy from a hotter system to a colder one increases the total number of joint microstates, since the colder system has a larger $$\beta$$. This also answers our question about the gas and the crystal. The definition only requires that we can count microstates, so it applies to both, and in thermal equilibrium their slopes are equal. The precise form $$1/k_BT$$ is chosen to agree with the ideal gas law, as we will verify at the end of this section.

### Pressure and chemical potential: the other two slopes

The dataset in the introduction was described not only by a temperature but also by a pressure. Can we also define the pressure by counting? The same argument works for anything two systems can exchange. If a movable wall lets them exchange volume, the slope that becomes equal is

$$\frac{\partial\ln\Omega}{\partial V} = \beta P$$

Why does this slope contain the pressure, i.e., the push on the wall? Suppose that the wall of an isolated box slowly moves outward and increases the volume by $$dV$$. The atoms push the wall and do the work $$P\,dV$$, so their energy decreases by the same amount. It is a result of mechanics that such a slow change preserves the number of microstates. Hence, the gain from the larger volume cancels the loss from the lower energy, i.e., $$\frac{\partial\ln\Omega}{\partial V}\,dV = \beta\,P\,dV$$. The factor $$\beta$$ simply converts an energy into a change of $$\ln\Omega$$.

At equal temperature, equal slopes mean equal pressure. If the two systems exchange atoms, the slope is

$$\frac{\partial\ln\Omega}{\partial N} = -\beta\mu$$

which defines the **chemical potential** $$\mu$$. This is the least familiar of the three. It plays the role for atoms that temperature plays for energy. If we move one atom from the first system to the second, $$\ln\Omega_1 + \ln\Omega_2$$ changes by $$\beta(\mu_1 - \mu_2)$$. The minus sign in the definition therefore ensures that atoms flow from high $$\mu$$ to low $$\mu$$.

{% include animation.liquid path="assets/img/blog/ens_exchange.webp" still="assets/img/blog/ens_exchange-still.webp" alt="Three pairs of boxes. In the first, energy passes through a fixed wall and the kinetic energies per atom on both sides become equal. In the second, a movable wall shifts until the pressures become equal. In the third, atoms pass through a gap until both sides have the same number of atoms." caption="Simulations of two ideal gases separated by three kinds of walls. The curves show the left (purple) and right (rose) side over time. Left: the wall passes on energy, and the kinetic energy per atom becomes equal. Middle: the wall can move, and the pressure \(Nk_BT/V\) becomes equal. Right: the wall has a gap, and the number of atoms per volume becomes equal. In the last two, both sides are kept at the same temperature. The curves fluctuate since there are only 80 to 120 atoms." loading="lazy" %}

The figure shows the three cases side by side. In the middle panel, the left side has 80 atoms and the right side has 40, so the wall moves until the left side has about two thirds of the volume. In the right panel, 68 atoms start on the left and only 12 on the right. For an ideal gas at a given temperature, the chemical potential increases with the number of atoms per volume, so the atoms flow to the right until both sides are equally dense.

### Checking the definitions on the ideal gas

We now have two definitions of pressure, the average push on a wall and a slope of $$\ln\Omega$$. They must give the same number. Let us check this for the gas in the introduction. Since its atoms do not interact, we can count its microstates. Each atom can be anywhere in the volume, which gives a factor $$V^N$$. The $$3N$$ velocity components must satisfy $$\sum\frac{1}{2}mv^2 = E$$, a sphere of radius proportional to $$\sqrt{E}$$ in $$3N$$ dimensions, which gives a factor of about $$E^{3N/2}$$ when $$N$$ is large:

$$\ln\Omega = N\ln V + \frac{3N}{2}\ln E + \text{const}$$

The two slopes are

$$\beta = \frac{3N}{2E}, \qquad \beta P = \frac{N}{V}$$

The first says $$E = \frac{3}{2}Nk_BT$$: each of the $$3N$$ directions of motion carries $$\frac{1}{2}k_BT$$. The second is $$PV = Nk_BT$$. Both match what we found from the kicks on the wall. This time, we only counted microstates and did not consider any collision or force.

## The Boltzmann Distribution

We can now return to the separation we made in the introduction, where we keep track of the atoms in a small system and describe its surroundings by a few numbers. For example, when simulating a protein in water, how much of the surrounding water should we include in the simulation? To answer this, we need to know what the surroundings do to the molecules that we keep.

Suppose we explicitly simulate 1,000 water molecules at 300 K. By specifying the temperature, we are implicitly assuming that the molecules can exchange energy with their surroundings. Since the surroundings may contain on the order of $$10^{23}$$ molecules, their temperature remains approximately constant throughout the simulation.

Unlike the isolated system we considered above, the subsystem can now have different energies. What is the probability of observing a particular microstate of this subsystem?

### Sharing energy at random

To build some intuition, let us return to the toy example where atoms share units of energy. This time, we consider 196 atoms and draw each of them as a column whose height is its energy. Initially, every atom has 4 units. At each iteration, we randomly select two atoms and transfer one unit of energy from the first to the second if the first has any energy left. What would the distribution of energy look like after repeating this procedure?

{% include animation.liquid path="assets/img/blog/ens_energy_swaps.webp" still="assets/img/blog/ens_energy_swaps-still.webp" alt="Left: a field of 3D columns that starts flat and becomes very uneven, with many short columns and a few tall ones. Right: a histogram that starts as a single bar at four and spreads into a decaying exponential that follows a dashed curve." caption="Random transfers of energy between 196 atoms, drawn as columns. Every atom starts with the same share. The histogram becomes very close to a decaying exponential, because that is what most arrangements of the energy look like. The dashed curve is the exact answer from counting, and the bars scatter around it because there are only 196 atoms." %}

Interestingly, although the average energy is still 4, the most common value is now zero, and about 59% of the atoms have less energy than the average. Why does an atom tend to have little energy, even though the transfers do not favor any atom?

Let us go back to three atoms that share three units of energy, for which we listed all 10 microstates. Each transfer is as likely as its reverse, so after many transfers all 10 microstates are equally likely. Now we look at the first atom only and ask how much energy it has. In the following figure, we sort the same 10 microstates by the answer.

{% include figure.liquid loading="lazy" path="assets/img/blog/ens_sorted_states.svg" alt="The ten tiles from the earlier figure, stacked in four columns by the energy of the first atom. There are 4 tiles for zero units, 3 for one unit, 2 for two units, and 1 for three units." class="img-fluid rounded" zoomable=true caption="The 10 microstates of three atoms with three units of energy, sorted by the energy of the first atom (dark). The other two atoms share what is left (pale)." %}

If the first atom has no energy, the other two have three units to share, which they can do in 4 ways: $$3+0$$, $$2+1$$, $$1+2$$, and $$0+3$$. If the first atom has one unit, only two units are left for the others, which gives 3 ways. If it has all three units, nothing is left to share, and there is only 1 way. Since the 10 microstates are equally likely, the first atom has zero, one, two, or three units with probability 40%, 30%, 20%, and 10%. Every microstate is equally likely, but low energies of the first atom occur in more of them.

The same happens with 196 atoms. Each additional unit held by one atom is a unit that the other 195 atoms cannot share, and this removes about 20% of their arrangements. As a result, each additional unit multiplies the probability by about 0.8. A quantity that shrinks by the same factor at every step is an exponential, which is what we observe in the histogram.

### From surroundings to an exponential

Now replace the first atom by our molecular system and the other atoms by its surroundings. The total energy $$E_{\text{tot}}$$ is fixed. If our system is in one particular microstate $$\mathbf{x}$$, the surroundings have energy $$E_{\text{tot}}-H(\mathbf{x})$$. All joint microstates are equally likely, so the probability of $$\mathbf{x}$$ is proportional to the number of options left for the surroundings:

$$p(\mathbf{x}) \propto \Omega_{\text{env}}\bigl(E_{\text{tot}}-H(\mathbf{x})\bigr)$$

Here, we neglected the interaction energy between the system and its surroundings. This is reasonable if only a thin layer at the boundary feels the outside. It also answers our question about the protein. A protein interacts strongly with the water next to it, so we should explicitly simulate enough water that the protein does not feel the boundary. The rest only enters through its temperature.

It remains to see how the number of options depends on $$H(\mathbf{x})$$. The surroundings are huge, so $$H(\mathbf{x})$$ is a tiny change for them and a first-order expansion of the logarithm is enough:

$$\ln\Omega_{\text{env}}(E_{\text{tot}}-\shade{amber}{H}) \approx \ln\Omega_{\text{env}}(E_{\text{tot}}) - \note{teal}{\beta H}{drop}$$

{% include animation.liquid path="assets/img/blog/ens_surroundings.webp" still="assets/img/blog/ens_surroundings-still.webp" alt="Left: a small box inside a large region of atoms. The atoms in the box turn from purple to amber as the box takes up energy. Middle: ln Omega of the surroundings against their energy is a straight line with slope beta. An amber segment of length H to the left leads to a teal drop of length beta H. Right: the probability of the microstate falls as an exponential of H." caption="What happens when the system takes the energy \(H\) from its surroundings. Middle: the surroundings have \(H\) less energy, so \(\ln\Omega_{\text{env}}\) decreases by \(\beta H\). The curve looks straight because \(H\) is tiny compared with \(E_{\text{tot}}\). Right: taking the exponential of this straight line gives the probability of the microstate. The amber segment is the same \(H\) in both plots." loading="lazy" %}

In the figure, the amber segment is the energy $$H$$ that the system takes from the surroundings, and the teal segment is the resulting drop $$\beta H$$ in $$\ln\Omega_{\text{env}}$$. This is the same effect as in the toy example, where each unit held by the first atom left fewer ways for the others.

Recall that $$\beta$$ in the second term is the slope of $$\ln\Omega_{\text{env}}$$, i.e., it is a property of the surroundings alone. Hence, we can characterize the effect of the surroundings on the distribution of the subsystem by a single scalar. Exponentiating both sides, we obtain the **Boltzmann distribution**.

> **Boltzmann distribution.** A system that exchanges energy with large surroundings at temperature $$T$$ has
>
> $$p(\mathbf{x}) = \frac{1}{Z}e^{-\beta H(\mathbf{x})}, \qquad Z = \int e^{-\beta H(\mathbf{x})}d\mathbf{x}$$
{: .block-lemma }

The normalization constant $$Z$$ is called the **partition function**.

Does this mean that our system most likely has almost no energy, like the atoms in the toy example? Note that $$p(\mathbf{x})$$ is the probability of a single microstate. An atom in the toy example has exactly one state for each energy, whereas a system of many atoms has $$\Omega(E)$$ microstates with energy $$E$$. To obtain the probability of the energy, we need to add them up.

$$p(E) \propto \note{gray}{\Omega(E)}{number of microstates}\,\note{gray}{e^{-\beta E}}{weight of each one}$$

For the ideal gas, this is approximately $$E^{3N/2}e^{-\beta E}$$. The first factor grows rapidly and the second one decays, so the product has a sharp peak near $$E = \frac{3}{2}Nk_BT$$. Individually, the microstates with low energy are the most likely, but there are too few of them to matter.

Temperature now seems to play two roles. Earlier we read it off the atoms, as their average kinetic energy. Here we impose it from outside. How can it be both? The $$T$$ in the Boltzmann distribution belongs to the surroundings, and it is an input. The kinetic energy of $$\frac{1}{2}k_BT$$ per direction of motion is a consequence. Since $$H$$ is a sum of the kinetic and potential energies, $$e^{-\beta H}$$ is a product of two factors, and the first one is a Gaussian with variance $$k_BT/m_i$$ for each component of $$\mathbf{v}_i$$. This holds for any potential $$U$$, which explains why the average kinetic energy measures the temperature of a crystal as well as that of a gas.

### Statistical ensembles

So far, only energy crosses the boundary. In a laboratory, a sample at atmospheric pressure can also expand, and a porous material takes up gas molecules from outside. If the walls let volume or atoms through, the surroundings lose those as well. The same expansion picks up one term for each quantity that can vary, with the slopes we found above. If we write down all the possible terms, we obtain

$$p(\mathbf{x},V,N) \propto e^{-\beta\,(H(\mathbf{x})\,+\,PV\,-\,\mu N)}$$

The standard **ensembles** differ only in which exchanges the walls allow, so each one keeps only some of these terms. At least one of the volume and the number of atoms stays fixed, since otherwise nothing would set the size of the system. Their names list what is held fixed.

A sealed box is NVE: nothing passes, and all microstates with $$H=E$$ are equally likely. If only energy passes, we get NVT with the weight $$e^{-\beta H}$$ from before. A lid that also lets the volume change gives NPT, with $$e^{-\beta(H+PV)}$$. Open sides that let energy and atoms through give $$\mu$$VT, with $$e^{-\beta(H-\mu N)}$$.

{% include animation.liquid path="assets/img/blog/ens_four_boxes.webp" still="assets/img/blog/ens_four_boxes-still.webp" alt="Four animated boxes of atoms. The sealed box has a flat energy line. The box on a warm floor has a jittering energy line. The third box has a teal lid that moves up and down, with a jittering volume line. The fourth has open sides through which atoms enter and leave, with a stepped atom count." caption="Simulations of the four ensembles with atoms that repel each other. Below each box is the quantity its walls let through. A sealed box keeps its energy. A warm floor lets the energy vary. A movable lid lets the volume vary. Open sides let the number of atoms vary. The dashed line is the average over the clip." %}

For example, in the NVT ensemble, we fix the temperature $$T$$ and allow the energy $$E$$ to fluctuate. In the NVE ensemble, we fix the energy instead.

At first glance, the factor $$e^{-\beta PV}$$ in the NPT ensemble seems to suggest that the volume should be close to zero. What are we missing? For an ideal gas, the energy is independent of the positions of the atoms. Integrating over the positions of the atoms gives an additional factor of $$V^N$$, which favors larger volumes.

$$p(V) \propto V^N e^{-\beta PV} \quad\Rightarrow\quad \langle V\rangle \approx \frac{Nk_BT}{P}$$

Hence, we recover the pressure exerted on the wall of the container by considering how the number of accessible configurations depends on the volume.

## Computing Macroscopic Quantities from the Partition Function

We now know the distribution of each ensemble up to its normalization constant. If you are familiar with energy-based models, you might think of $$Z$$ as a normalization constant that we would like to avoid computing. In statistical mechanics, computing this quantity is often the main objective. To see why, recall that the Boltzmann distribution belongs to the **exponential family**, with sufficient statistic $$H$$ and natural parameter $$-\beta$$. We can therefore compute the moments of the energy by differentiating $$\ln Z$$. In particular, the first derivative gives the average energy, $$-\partial\ln Z/\partial\beta = \langle H\rangle$$.

### Free energy: how much probability a set of microstates has

Besides averages, we often want to know in which of several states we will find the system. Suppose that a protein can be either folded or unfolded. Which of the two will we observe more often? Each of them is a set of microstates. Let $$Z_A$$ denote the integral of $$e^{-\beta H}$$ over a set $$A$$. The probability of observing the protein in this set is $$P(A) = Z_A/Z$$. As with the entropy, it is convenient to take the logarithm. We define the **free energy** of the set as

$$F_A = -k_BT\ln Z_A$$

If $$A$$ contains all the microstates, this is $$F = -k_BT\ln Z$$, which is called the **Helmholtz free energy**. The difference between two sets tells us how much more likely one is than the other, and the normalization constant $$Z$$ cancels.

$$F_B - F_A = -k_BT\ln\frac{Z_B}{Z_A} = -k_BT\ln\frac{P(B)}{P(A)}$$

Why is it not enough to compare the average energies of the two sets? Suppose that $$A$$ contains $$\Omega_A$$ microstates which all have the same energy $$E$$. The average energy is then $$E$$, no matter how many microstates there are. In contrast, $$Z_A = \Omega_A e^{-\beta E}$$ adds up all of them, so

$$F_A = E - k_BT\ln\Omega_A$$

The free energy consists of two parts: the energy of the microstates, and their number, which enters through the entropy $$k_B\ln\Omega_A$$. A set can be likely because its microstates have low energy, or because there are many of them. The following example isolates the second effect.

{% include figure.liquid loading="lazy" path="assets/img/blog/ens_free_energy.svg" alt="Left: an energy curve with a narrow valley A and a wide valley B of the same depth, with samples as dots along the curve. Right: three bar charts. The average energy is 0.5 for both. The share of samples is 20 percent for A and 80 percent for B. The free energy is 1.6 for A and 0.2 for B." class="img-fluid rounded" zoomable=true caption="Samples from the Boltzmann distribution of one particle in a narrow and a wide valley of equal depth. Energies are in units of \(k_BT\). The free energies are relative to that of the whole landscape, i.e., \(F_A - F = -k_BT\ln P(A)\)." %}

Each sample has an energy, given by its height on the curve. If we average it over the samples in each valley, we obtain 0.5 for both. To see which valley is more likely, we need to count the samples instead. The wide valley contains four times as many, so its free energy is lower by $$k_BT\ln 4 \approx 1.4\,k_BT$$. No individual sample tells us this.

When the microstates have different energies, the same decomposition holds with averages. The entropy of a distribution is $$S = -k_B\langle\ln p\rangle$$, which reduces to $$k_B\ln\Omega$$ when all $$\Omega$$ microstates are equally likely. Inserting $$\ln p = -\beta H-\ln Z$$ gives

$$F = -k_BT\ln Z = \note{amber}{\langle H\rangle}{average energy} - T\,\note{gray}{S}{entropy}$$

This also explains why $$F$$ is harder to estimate than the average energy. Given samples from the Boltzmann distribution, it is straightforward to estimate the average energy. On the other hand, estimating $$F$$ itself is difficult, since evaluating the unnormalized density of a sample still leaves the normalization constant unknown. Fortunately, in many applications we only need the difference in free energy between two sets, as in the example of the protein.

### Why do we call it free energy?

So far, $$F$$ only tells us about probabilities, and this does not explain its name. The name comes from the laboratory, where a drop in $$F$$ is the most work we can extract from a system at fixed temperature. What does this have to do with a normalizer? To do work, we need to change the system from outside, e.g., by moving a wall or stretching a molecule. This changes the energy function $$H$$ itself. As an example, consider a particle in a bowl $$U = \frac{1}{2}\kappa x^2$$. If we stiffen the bowl from $$\kappa$$ to $$\kappa + d\kappa$$, the energy of a particle at $$x$$ increases by $$\frac{1}{2}x^2 d\kappa$$ even if the particle does not move.

However, the energy of the particle can also change without any work, e.g., when its surroundings become warmer. To separate the two, note that the average energy $$\langle H\rangle = \int p\,H\,d\mathbf{x}$$ has two factors, so it can change in two ways:

$$d\langle H\rangle = \note{gray}{\int p\,dH\,d\mathbf{x}}{work we do} + \note{gray}{\int H\,dp\,d\mathbf{x}}{heat we add}$$

**Work** changes the energy of the microstates while the atoms stay where they are. **Heat** moves probability between microstates of fixed energy. The following figure shows both for the particle in the bowl.

{% include figure.liquid loading="lazy" path="assets/img/blog/ens_work_heat.svg" alt="Two bowls with samples as dots. Left, work: the bowl becomes steeper and each dot moves straight up with it. Right, heat: the bowl is unchanged and the dots move outward and up along its walls." class="img-fluid rounded" zoomable=true caption="Two ways to raise the average energy. Hollow dots are the samples before the change, and filled dots are the samples after it. Left: we stiffen the bowl, and each sample is lifted while it stays at the same position. Right: we add heat, and the samples spread to positions with higher energy." %}

For the Boltzmann distribution, the heat term equals $$T\,dS$$. This is the definition of entropy that nineteenth-century physicists used, long before anyone counted microstates.[^clausius] At fixed temperature, what remains is the work:

$$\text{work we do} = d\langle H\rangle - T\,dS = d\bigl(\langle H\rangle - TS\bigr) = dF$$

This is the work we do on the system. The work we can extract has the opposite sign, so if $$F$$ drops by 3 joules, the system delivers 3 joules to us. In this sense, $$F$$ is the part of the energy that is free to become work, and the rest is exchanged as heat. This holds when we change the system so slowly that it stays in equilibrium. When we go faster, some work is wasted. The post on [Jarzynski's equality](/blog/2026/path-measures-generative-models/) starts from there and shows how to estimate differences of $$F$$ anyway.

### Heat capacity: the spread of the energy

The first derivative of $$\ln Z$$ gave us the average energy. The next derivative tells us about the spread around it. The second derivative of $$\ln Z$$ with respect to $$\beta$$ is the variance of the energy. It is also, up to constants, the change of the average energy with temperature, which is the **heat capacity**:

> **Fluctuation and response.**
>
> $$C_V = \frac{\partial\langle H\rangle}{\partial T} = \frac{\mathrm{Var}(H)}{k_BT^2}$$
{: .block-lemma }

Why should the fluctuations of the energy at one temperature tell us about its value at another? When we lower $$\beta$$, the microstates with high energy gain probability relative to those with low energy. If the energy fluctuates a lot, there are many such microstates to shift the probability to, so the average changes a lot. If all the microstates had the same energy, changing $$\beta$$ would have no effect.

This is an interesting result from the perspective of sampling. To estimate how the average energy changes with temperature, we might initially consider running simulations at several different temperatures. The above identity tells us that it suffices to estimate the variance of the energy at a *single* temperature. Similarly, we can estimate the compressibility from the fluctuations of the volume in the NPT ensemble, since $$-\partial\langle V\rangle/\partial P = \beta\,\mathrm{Var}(V)$$.

{% include figure.liquid loading="eager" path="assets/img/blog/ens_fluctuations.svg" alt="Left: energy distributions for 10, 100, and 1000 atoms, each narrower than the last. Right: heat capacity against temperature. A line from heating the box passes through points computed from energy fluctuations." class="img-fluid rounded" zoomable=true caption="(a) Exact energy distribution of a gas without forces at fixed temperature. The relative spread shrinks as \(1/\sqrt{N}\). Curves are scaled to the same height. (b) Heat capacity of the 40-atom NVT box, computed in two ways. The line is the slope of the average energy as we raise the temperature. The points use only the energy fluctuations at a single temperature, with standard errors from six runs." %}

Panel (a) shows the distribution $$p(E)$$ from the previous section, with its peak near the average. As we increase the number of atoms, the peak becomes sharper. This explains why macroscopic quantities look steady and why the choice of ensemble often does not matter for large systems. With $$10^{23}$$ atoms, the energy at fixed temperature varies by only a few parts in $$10^{12}$$, so we obtain nearly the same averages per atom whether we fix $$T$$ or $$E$$. This does not apply to the fluctuations themselves. In the NVE ensemble, the variance of $$H$$ is zero for any number of atoms, so we need NVT samples to use the above identity.

Panel (b) verifies the identity for the NVT box in the previous animation. To obtain the line, we need simulations at several temperatures. In contrast, each point only uses the fluctuations at a single temperature, and the two estimates agree within approximately two standard errors. Of the total of about $$69\,k_B$$, the kinetic energy accounts for $$\frac{3}{2}k_B$$ per atom, i.e., $$60\,k_B$$, and the repulsion between the atoms accounts for the rest.

### Summary of thermodynamic quantities

<div class="table-responsive" markdown="1">

| Quantity | In the laboratory | In terms of atoms |
|---|---|---|
| Energy $$E$$ | heat and work put in | $$\langle H\rangle$$ |
| Pressure $$P$$ | push on a wall per area | average of kicks; $$k_BT\,\partial\ln\Omega/\partial V$$ |
| Temperature $$T$$ | equal after contact | $$1/k_BT = \partial\ln\Omega/\partial E$$ |
| Entropy $$S$$ | rises by heat added divided by $$T$$ | $$-k_B\langle\ln p\rangle$$ |
| Free energy $$F$$ | its drop is the most work we can extract at fixed $$T$$ | $$-k_BT\ln Z$$ |
| Heat capacity $$C_V$$ | heat needed per degree | $$\mathrm{Var}(H)/k_BT^2$$ |

</div>

## Sampling an Ensemble

Suppose that we want to analyze a system for some application. For example, we might ask how often a protein is folded at 300 K, or how much gas a porous material takes up at a given pressure. Each of these quantities is an average over an ensemble. However, we cannot compute the average directly, since it is an integral over the positions and velocities of all the atoms. Instead, we sample microstates from the ensemble and average over the samples.

How do we obtain such samples? A natural approach is **molecular dynamics**, which models how the atoms move. Starting from some microstate, we repeatedly compute the forces on the atoms and move them forward by a small time step. The microstates along the resulting trajectory are our samples. For this to work, the motion has to satisfy the ensemble, i.e., the trajectory should visit the microstates as often as the distribution of the ensemble prescribes.

If the atoms simply follow Newton's equations, their energy is conserved, so we can only sample from the NVE ensemble. In the other ensembles, the system exchanges energy, volume, or atoms with its surroundings. Since we do not simulate the surroundings, we need to add their effect to the motion of the atoms.

### Thermostats

To sample from the NVT ensemble, we introduce a **thermostat** that models the exchange of energy with the surroundings. A naive approach would be to rescale the velocities at every step so that the kinetic energy agrees with its expected value at temperature $$T$$. However, we just saw that the fluctuations in energy themselves have a physical meaning. By fixing the kinetic energy to its expectation, we would be sampling from an incorrect distribution.[^bussi]

Two widely used approaches to this problem are the following.

- **Nosé-Hoover** (<span id="cite-nose1984"></span>[Nosé, 1984](#ref-nose1984); <span id="cite-hoover1985"></span>[Hoover, 1985](#ref-hoover1985)) replaces the forced rescaling by feedback. It adds one variable that acts as adjustable friction. The friction rises when the atoms are too fast and becomes negative when they are too slow.
- **Langevin dynamics** adds constant friction and random kicks, as if invisible solvent atoms were hitting ours:

  $$m\,d\mathbf{v} = \mathbf{F}\,dt - \gamma m\mathbf{v}\,dt + \sqrt{2\gamma mk_BT}\,d\mathbf{w}$$

  Here, $$\gamma$$ is the friction coefficient and $$d\mathbf{w}$$ is Gaussian noise with zero mean and variance $$dt$$ in each component. Friction removes energy and noise returns it.

Why does Langevin dynamics leave the Boltzmann distribution unchanged? We can consider the two parts of the equation separately. The first part is Newton's equation, which conserves $$H$$ and moves probability around only among microstates of equal energy.[^liouville] For the second part, friction reduces the variance of each velocity component at the rate $$2\gamma$$ times the variance, and the noise increases it at the rate $$2\gamma k_BT/m$$. The two balance when the variance is $$k_BT/m$$, which is precisely that of the Boltzmann distribution. The post on the [Fokker-Planck equation](/blog/2026/fokker-planck-equation/) explains this balance between drift and noise in more detail.

Nosé-Hoover dynamics also leaves the Boltzmann distribution unchanged. However, this only tells us that samples from the correct distribution remain correct. Does a single trajectory reach the right distribution from an arbitrary starting point? The smallest possible test is one particle in a bowl, $$U = \frac{1}{2}x^2$$ with $$m = k_BT = 1$$. The target is a round Gaussian in position and velocity:

{% include animation.liquid path="assets/img/blog/ens_thermostats.webp" still="assets/img/blog/ens_thermostats-still.webp" alt="Three panels of velocity against position over a round shaded target. Left: the particle follows a single circle. Middle: it fills a thin closed band. Right: it fills the whole shaded disk." caption="One particle in a bowl, with velocity against position. Shading shows the Boltzmann distribution. Plain dynamics (NVE) stays on a ring of constant energy. Nosé-Hoover, from this starting point, stays in a thin band. Langevin dynamics covers the distribution." %}

In the middle panel, the Nosé-Hoover thermostat gives $$\langle v^2\rangle = 1.00$$, which agrees with the target value. However, if we look at the distribution of the samples, we can see that the trajectory visits neither the center nor the outer region of the distribution. In fact, the empirical value of $$\langle x^2\rangle$$ is $$0.78$$, whereas the target value is $$1$$. This is an example where we obtain the correct temperature even though we fail to sample from the target distribution. The problem is similar to a Markov chain with the correct stationary distribution that fails to mix. Nosé-Hoover does not involve any randomness, so it relies on the motion of the atoms to explore all the microstates, a property called **ergodicity**. The motion of a single particle in a bowl is too regular for this. With many interacting atoms, the motion is usually chaotic, and Nosé-Hoover is widely used for such systems. The random kicks of Langevin dynamics help even in the case of a single particle.

Even if a thermostat samples from the correct distribution, it changes the motion itself. Friction slows diffusion, for example. When rates or transport matter, a common practice is to equilibrate with a thermostat and then measure in NVE, or to use very weak coupling.

### Barostats

To sample from the NPT ensemble, the volume has to fluctuate as well. In the animation of the four ensembles, we used a movable lid. The atoms push the lid up, and the pressure of the surroundings pushes it down. However, a real lid is inconvenient in a simulation, since the atoms next to it behave differently from those in the middle of the system. A **barostat** keeps the idea of the lid but applies it to the whole box. The box expands or shrinks uniformly, and the positions of the atoms are scaled together with it.

How should the volume change over time? Let $$P_{\text{int}}$$ denote the pressure that the atoms exert at the current instant, which we compute from their velocities and forces as in the section on pressure. If $$P_{\text{int}}$$ is larger than the pressure $$P$$ of the surroundings, the atoms win and the box should expand. Otherwise, it should shrink. <span id="cite-andersen1980"></span>[Andersen (1980)](#ref-andersen1980) proposed to treat the volume like the position of a piston that obeys Newton's equation:

$$W\frac{d^2V}{dt^2} = \note{amber}{P_{\text{int}}}{atoms} - \note{teal}{P}{surroundings}$$

Here, $$W$$ plays the role of the mass of the piston. It is a parameter of the simulation that determines how fast the volume responds.

{% include animation.liquid path="assets/img/blog/ens_barostat.webp" still="assets/img/blog/ens_barostat-still.webp" alt="Left: a square box of atoms that starts small and expands. Amber arrows push outward from the box and teal arrows push inward. Right: the push of the atoms starts at twice the outside pressure, drops, and then fluctuates around it. The volume grows, overshoots, and then fluctuates." caption="A barostat acting on an ideal gas of 64 atoms in two dimensions, combined with a thermostat. The amber arrows show the push of the atoms, and the teal arrows show the constant pressure of the surroundings." loading="lazy" %}

In the figure, we start from a box with half of its typical volume. The atoms then push about twice as hard as the surroundings, so the box expands. As the volume grows, the push of the atoms becomes weaker, until the two pressures are similar. The box does not settle at a fixed size, however. The push of a small number of atoms varies from one instant to the next, so the volume keeps fluctuating. Together with a thermostat, these fluctuations follow the NPT ensemble. The choice of $$W$$ changes how fast the volume fluctuates, but not its distribution.

Why do we need Newton's equation for this? It might seem simpler to directly move the volume toward the value where the two pressures agree. The Berendsen barostat (<span id="cite-berendsen1984"></span>[Berendsen et al., 1984](#ref-berendsen1984)) does this by changing the volume at a rate proportional to $$P_{\text{int}} - P$$. Recall from the section on ensembles that the volume of an ideal gas follows $$p(V) \propto V^N e^{-\beta PV}$$, so we can check whether each barostat samples from the correct distribution.

{% include figure.liquid loading="lazy" path="assets/img/blog/ens_volume_spread.svg" alt="Left: the volume over time for the piston, which fluctuates widely, and for the Berendsen barostat, which stays close to the average. Right: histograms of the volume. The histogram of the piston follows the dashed exact curve. That of the Berendsen barostat is much narrower and taller." class="img-fluid rounded" zoomable=true caption="The volume of the same gas with two different barostats. Left: a part of one trajectory for each. Right: histograms over 500 trajectories, together with the exact distribution of the NPT ensemble (dashed)." %}

The average volume is 65 for the piston and 64 for the Berendsen barostat, so both are close to the exact value of 65. However, the standard deviation is 8.1 for the piston, in agreement with the exact value, and only 3.2 for the Berendsen barostat with the relaxation time we used. This is the same problem as with the thermostat that fixes the kinetic energy. The average is correct, but the fluctuations are not (<span id="cite-gromacs2026"></span>[GROMACS, 2026](#ref-gromacs2026)). For example, if we estimate the compressibility from the variance of the volume, we would underestimate it by a factor of about six in this example.

For a crystal, the shape of the box matters in addition to its volume. The method of <span id="cite-parrinello1981"></span>[Parrinello and Rahman (1981)](#ref-parrinello1981) extends the piston to this case by giving each edge of the box its own equation of motion.

### Grand canonical Monte Carlo

Let us return to the porous material at the beginning of this section. How much gas does it take up? Gas molecules enter and leave the pores, so we need to sample from the $$\mu$$VT ensemble, which is also called the **grand canonical ensemble**. Here, molecular dynamics becomes inconvenient. The energy and the volume can change gradually, but the number of atoms cannot. There are either 20 atoms or 21, and nothing in between. We could also simulate a large reservoir of gas next to the material, but then we would spend most of the computation on atoms outside the pores.

**Monte Carlo** avoids this problem by giving up on how the atoms actually move. To compute an average over the ensemble, we only need samples from the correct distribution. We are therefore free to jump from one microstate to another in any way, as long as the jumps leave this distribution unchanged.

To see how this works, let us first keep the number of atoms fixed. We pick a random atom and propose to shift it by a random displacement. Let $$\Delta U$$ be the resulting change in energy. The Metropolis rule (<span id="cite-metropolis1953"></span>[Metropolis et al., 1953](#ref-metropolis1953)) accepts the proposal with probability

$$\min\left(1,\, e^{-\beta\Delta U}\right)$$

and otherwise keeps the current microstate. Why does this leave the Boltzmann distribution unchanged? Consider two microstates $$a$$ and $$b$$, where the energy of $$b$$ is higher by $$\Delta U$$. A jump from $$b$$ to $$a$$ is always accepted, whereas a jump from $$a$$ to $$b$$ is accepted with probability $$e^{-\beta\Delta U}$$. On the other hand, the Boltzmann distribution makes $$b$$ less likely than $$a$$ by exactly the same factor. Hence, jumps from $$a$$ to $$b$$ occur as often as jumps from $$b$$ to $$a$$, and neither of them gains probability. This property is called **detailed balance**.

To let the number of atoms vary, we add two more moves. We can insert an atom at a random position, or delete an atom chosen at random.

{% include figure.liquid loading="lazy" path="assets/img/blog/ens_gcmc_moves.svg" alt="Three boxes of atoms. In the first, one atom is shifted. In the second, a new atom enters at a random position. In the third, an atom is removed. The acceptance probability is written below each box." class="img-fluid rounded" zoomable=true caption="The three moves of grand canonical Monte Carlo and the probability of accepting each of them. Here, \(\Delta U\) is the energy after the move minus the energy before it, and \(N\) is the number of atoms before the move." %}

The rules for insertion and deletion follow from the same balance between a jump and its reverse. Compared with the first rule, there are two new factors.

- The factor $$e^{\beta\mu}$$ comes from the surroundings. In the $$\mu$$VT ensemble, each additional atom multiplies the weight of a microstate by $$e^{\beta\mu}$$. A larger chemical potential means that the surroundings give up their atoms more easily, so insertions are accepted more often.
- The factor $$V/(N+1)$$ corrects for the number of choices. An insertion can place the new atom anywhere in the volume $$V$$, whereas the reverse move has to pick this particular atom among the $$N+1$$ atoms that are now present.

The remaining constant $$\Lambda$$ is a length called the thermal wavelength, which accounts for the velocity of the new atom.[^wavelength] The post on [gas adsorption](/blog/2026/adsorption-gcmc-classical-dft/) derives these rules step by step.

How do these moves find the right number of atoms? For an ideal gas, $$\Delta U = 0$$, so the rules depend only on $$N$$. Suppose that the volume and the chemical potential are such that $$Ve^{\beta\mu}/\Lambda^3 = 40$$.

{% include figure.liquid loading="lazy" path="assets/img/blog/ens_gcmc_balance.svg" alt="Left: the probability of accepting an insertion is one below 40 atoms and then falls. The probability of accepting a deletion rises in a straight line and reaches one at 40 atoms. Right: the histogram of the number of atoms has its peak near 40 and follows the dashed exact curve." class="img-fluid rounded" zoomable=true caption="Grand canonical Monte Carlo for an ideal gas with \(Ve^{\beta\mu}/\Lambda^3 = 40\). Left: the probability of accepting an insertion (teal) and a deletion (rose) when there are \(N\) atoms. Right: the number of atoms in the samples, together with the exact distribution of the \(\mu\)VT ensemble (dashed), which is a Poisson distribution with mean 40." %}

With fewer than 40 atoms, every insertion is accepted, while many deletions are rejected, so $$N$$ tends to increase. With more than 40 atoms, the opposite happens. As a result, $$N$$ fluctuates around 40, and the samples match the exact distribution.

However, we asked for the uptake at a given pressure, whereas the rules contain $$\mu$$. The ideal gas also tells us how the two are related. Its average number of atoms is $$\langle N\rangle = Ve^{\beta\mu}/\Lambda^3$$. Combining this with $$PV = Nk_BT$$ gives

$$P = k_BT\,\frac{e^{\beta\mu}}{\Lambda^3}$$

Therefore, if the gas outside the material is dilute, specifying its pressure is equivalent to specifying $$\mu$$. This is how we can ask for the amount of gas taken up at a given pressure.

Now we can apply the three moves to the porous material. The atoms interact with each other and with the material, so $$\Delta U$$ is no longer zero.

{% include animation.liquid path="assets/img/blog/ens_gcmc.webp" still="assets/img/blog/ens_gcmc-still.webp" alt="Left: a box with four large gray discs that represent the material. Atoms are inserted, moved, and deleted between the discs. Accepted proposals are teal and rejected ones are rose. Right: the energy change and the acceptance probability of each proposal, and the number of atoms, which rises from zero and then fluctuates around a dashed line." caption="Grand canonical Monte Carlo for a simple two-dimensional porous material (gray discs). The first 12 proposals are shown one at a time. Teal proposals are accepted and rose ones are rejected. Then the movie switches to a time lapse. An atom that crosses an edge of the box appears at the opposite edge. In two dimensions, \(V/\Lambda^3\) is replaced by the area divided by \(\Lambda^2\)." loading="lazy" %}

We start from an empty material. An insertion on top of the material or of another atom has a very high energy, so it is rejected. An insertion into the open space between the discs is readily accepted, and even more so next to a surface, which attracts the atom and lowers the energy. Deletions are rarely accepted at this stage, since there are far fewer atoms than usual, as we saw for the ideal gas. After a few hundred proposals, insertions and deletions balance, and the number of atoms fluctuates around 17. This average is the uptake that we were looking for.

Note that the sequence of microstates does not describe how the gas enters the pores, since an atom can appear in the middle of the material without passing through its surface. We can use the samples to estimate averages, but not how long it takes to fill the material.

## What a Generative Model Learns

We can now return to the question in the introduction, namely what it means to sample molecular configurations at 300 K and 1 bar. Let us start with the temperature alone, i.e., with a dataset generated in the NVT ensemble at 300 K. Assuming that the simulation has equilibrated and explored the relevant states, the density of the microstates is proportional to $$e^{-\beta H}$$ for the corresponding value of $$\beta$$.

In practice, we often train a generative model using only the positions of the atoms. What distribution are we modeling in this case? Since $$H$$ is the sum of the kinetic and potential energies, the Boltzmann distribution factorizes into a Gaussian distribution over the velocities and the following distribution over the positions.

$$p(\mathbf{r}) = \frac{1}{Z_r}e^{-\beta U(\mathbf{r})}$$

This is exactly the form of an energy-based model, where the energy is given by the potential energy function up to a multiplicative constant.

The connection to score-based generative models becomes more apparent if we take the gradient of the log density with respect to the positions.

$$\nabla\ln p(\mathbf{r}) = -\beta\nabla U(\mathbf{r}) = \beta\,\mathbf{F}(\mathbf{r})$$

In other words, the score of the equilibrium distribution is simply the force divided by $$k_BT$$. For a diffusion model, this correspondence holds at zero noise.

What changes when we add the pressure of 1 bar? In the NPT ensemble, the size of the box varies from one sample to another. Hence, the positions alone do not specify a sample, and the model should generate the volume together with the positions.

$$p(\mathbf{r}, V) \propto e^{-\beta\,(U(\mathbf{r};V)\,+\,PV)}$$

Note that the parameters $$T$$, $$P$$, and $$\mu$$ determine the distribution we are trying to learn. A model trained at 300 K does not describe 400 K. If the energy function is known, its samples can be reweighted by $$e^{-(\beta'-\beta)U}$$, which works while the two distributions overlap.

What can we compute from the samples at the temperature of the training data? Suppose that our generative model reproduces the average energy of the reference simulation. Can we also use it to predict the heat capacity? As we saw in the thermostat example, matching the mean does not guarantee that the variance is correct. To estimate the heat capacity, we need to reproduce the fluctuations in energy as well.

Also note that the formula contains the variance of the total energy, whereas a model of the positions only gives us the potential energy $$U$$. Since the velocities are independent of the positions, we can add their known contribution.

$$C_V = \note{gray}{\frac{3}{2}Nk_B}{velocities} + \note{gray}{\frac{\mathrm{Var}(U)}{k_BT^2}}{positions}$$

For example, an ideal gas has $$U = 0$$, so its heat capacity comes entirely from the first term.

Which other quantities can we compute from the samples? To estimate a difference in free energy between two sets of configurations, we can count how often the model generates each of them, using the relation from the previous section. On the other hand, rates and diffusion constants depend on how the system moves from one configuration to the next, so equilibrium samples are not enough.

Counting inherits any error of the model. If we can also evaluate the density $$q(\mathbf{r})$$ of the generative model, we can use importance sampling to correct for the discrepancy between the model and the target distribution, provided that the model covers the support of the target. In particular, the average of the importance weights $$e^{-\beta U(\mathbf{r})}/q(\mathbf{r})$$ estimates $$Z_r$$, from which we can compute the configurational contribution to the free energy. This is the idea behind Boltzmann generators (<span id="cite-noe2019"></span>[Noé et al., 2019](#ref-noe2019)).

## Conclusion

In this post, we started from Newton's equations of motion and derived the Boltzmann distribution by counting the microstates of the surroundings. Depending on which quantities a system can exchange with its surroundings, we obtain different distributions over the microstates, i.e., different ensembles.

From an ML perspective, specifying an ensemble amounts to specifying a target distribution. The distinction between the quantities we can estimate from its samples, those that require its normalization constant, and those that depend on the dynamics is particularly relevant when using a generative model for molecular simulation.

## References

- <span id="ref-frenkel2001"></span>Frenkel, D. & Smit, B. (2001). *Understanding Molecular Simulation: From Algorithms to Applications*. Academic Press. <a href="#cite-frenkel2001" class="reversefootnote" role="doc-backlink">↩</a>
- <span id="ref-tuckerman2010"></span>Tuckerman, M. E. (2010). *Statistical Mechanics: Theory and Molecular Simulation*. Oxford University Press. <a href="#cite-tuckerman2010" class="reversefootnote" role="doc-backlink">↩</a>
- <span id="ref-nose1984"></span>Nosé, S. (1984). A unified formulation of the constant temperature molecular dynamics methods. [J. Chem. Phys. 81, 511](https://doi.org/10.1063/1.447334). <a href="#cite-nose1984" class="reversefootnote" role="doc-backlink">↩</a>
- <span id="ref-hoover1985"></span>Hoover, W. G. (1985). Canonical dynamics: Equilibrium phase-space distributions. [Phys. Rev. A 31, 1695](https://doi.org/10.1103/PhysRevA.31.1695). <a href="#cite-hoover1985" class="reversefootnote" role="doc-backlink">↩</a>
- <span id="ref-metropolis1953"></span>Metropolis, N., Rosenbluth, A. W., Rosenbluth, M. N., Teller, A. H. & Teller, E. (1953). Equation of state calculations by fast computing machines. [J. Chem. Phys. 21, 1087](https://doi.org/10.1063/1.1699114). <a href="#cite-metropolis1953" class="reversefootnote" role="doc-backlink">↩</a>
- <span id="ref-noe2019"></span>Noé, F., Olsson, S., Köhler, J. & Wu, H. (2019). Boltzmann generators: Sampling equilibrium states of many-body systems with deep learning. [Science 365, eaaw1147](https://doi.org/10.1126/science.aaw1147). <a href="#cite-noe2019" class="reversefootnote" role="doc-backlink">↩</a>
- <span id="ref-bussi2007"></span>Bussi, G., Donadio, D. & Parrinello, M. (2007). Canonical sampling through velocity rescaling. [J. Chem. Phys. 126, 014101](https://doi.org/10.1063/1.2408420). <a href="#cite-bussi2007" class="reversefootnote" role="doc-backlink">↩</a>
- <span id="ref-andersen1980"></span>Andersen, H. C. (1980). Molecular dynamics simulations at constant pressure and/or temperature. [J. Chem. Phys. 72, 2384](https://doi.org/10.1063/1.439486). <a href="#cite-andersen1980" class="reversefootnote" role="doc-backlink">↩</a>
- <span id="ref-berendsen1984"></span>Berendsen, H. J. C., Postma, J. P. M., van Gunsteren, W. F., DiNola, A. & Haak, J. R. (1984). Molecular dynamics with coupling to an external bath. [J. Chem. Phys. 81, 3684](https://doi.org/10.1063/1.448118). <a href="#cite-berendsen1984" class="reversefootnote" role="doc-backlink">↩</a>
- <span id="ref-parrinello1981"></span>Parrinello, M. & Rahman, A. (1981). Polymorphic transitions in single crystals: A new molecular dynamics method. [J. Appl. Phys. 52, 7182](https://doi.org/10.1063/1.328693). <a href="#cite-parrinello1981" class="reversefootnote" role="doc-backlink">↩</a>
- <span id="ref-gromacs2026"></span>GROMACS. (2026). Molecular dynamics: pressure coupling. [Reference manual](https://manual.gromacs.org/current/reference-manual/algorithms/molecular-dynamics.html#pressure-coupling). <a href="#cite-gromacs2026" class="reversefootnote" role="doc-backlink">↩</a>

[^count]: Positions and velocities are continuous, so "number" means phase-space volume in a thin energy shell, measured in units of $$h^{3N}$$ and divided by $$N!$$ for identical atoms. These constants shift $$\ln\Omega$$ and do not affect slopes in $$E$$ or $$V$$. They do matter when $$N$$ changes, so the weight for $$\mu$$VT must be read with the measure $$d\mathbf{r}\,d\mathbf{p}/(N!\,h^{3N})$$, where $$\mathbf{p}=m\mathbf{v}$$.

[^bussi]: Rescaling can be repaired. Stochastic velocity rescaling (<span id="cite-bussi2007"></span>[Bussi et al., 2007](#ref-bussi2007)) draws the target kinetic energy at random from the correct distribution.

[^clausius]: Since $$\int dp\,d\mathbf{x}=0$$, differentiating $$S=-k_B\int p\ln p\,d\mathbf{x}$$ gives $$dS=-k_B\int \ln p\,dp\,d\mathbf{x}$$. Inserting $$\ln p=-\beta H-\ln Z$$ gives $$dS = k_B\beta\int H\,dp\,d\mathbf{x}$$, which is the heat divided by $$T$$.

[^liouville]: More precisely, Newton's equations also preserve volume in the space of positions and velocities (Liouville's theorem). A density that is a function of $$H$$ alone therefore stays the same.

[^wavelength]: For an atom of mass $$m$$, it is $$\Lambda = h/\sqrt{2\pi mk_BT}$$, where $$h$$ is Planck's constant. It appears when we integrate the Boltzmann factor over the velocity of the atom, using the measure in the first footnote. Monte Carlo moves only change the positions, so the velocities enter only through this constant.
