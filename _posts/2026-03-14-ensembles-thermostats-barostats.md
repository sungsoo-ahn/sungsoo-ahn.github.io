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

If you work on generative models for molecular systems, you might have seen terms such as NVT and NPT in the description of a dataset. For example, what does it mean to sample molecular configurations at a temperature of 300 K and a pressure of 1 bar? In the dataset, all we have may be the 3D coordinates of the atoms.

To understand the relation between these two descriptions, let us first consider a box containing an ideal gas. Although the pressure of the gas is almost constant, the force exerted on the wall by an individual atom varies significantly over time.

{% include animation.liquid path="assets/img/blog/ens_pressure.webp" still="assets/img/blog/ens_pressure-still.webp" alt="Left: a glass box of small moving atoms with a teal wall on the right. Top right: separate spikes, one for each atom that hits the wall. Bottom right: the average push per area, which jumps at first and then settles near a dashed line." caption="One box, two descriptions. Atoms are colored by kinetic energy, from purple (slow) to amber (fast). Top: the kick from each atom that hits the teal wall. Bottom: the average push per unit area so far. With 150 atoms it still wobbles around the value \(Nk_BT/V\), which we will derive below for \(N\) atoms in a volume \(V\) at temperature \(T\). With \(10^{23}\) atoms, no gauge could see the wobble." %}

The positions and velocities of the individual atoms constitute a **microscopic** description of the system, whereas quantities such as pressure and temperature constitute a **macroscopic** description. Statistical mechanics relates the two by considering a probability distribution over the microscopic states.

In this post, I will explain how this distribution is determined by the macroscopic quantities we fix, and how we can sample from the resulting distribution using molecular simulation. For more details, I would recommend <span id="cite-frenkel2001"></span>[Frenkel and Smit (2001)](#ref-frenkel2001) and <span id="cite-tuckerman2010"></span>[Tuckerman (2010)](#ref-tuckerman2010).

## Microscopic and Macroscopic Descriptions

A **microstate** is everything about the atoms at one instant: the positions $$\mathbf{r}$$ and velocities $$\mathbf{v}$$ of all $$N$$ atoms. We write $$\mathbf{x} = (\mathbf{r},\mathbf{v})$$. Its energy is kinetic plus potential:

$$H(\mathbf{x}) = \sum_{i=1}^{N}\frac{1}{2}m_i\lVert\mathbf{v}_i\rVert^2 + U(\mathbf{r})$$

The potential energy $$U$$ accounts for the interactions between the atoms, including the bonded and electrostatic interactions. Given the potential energy function, we can compute the force on each atom by taking its negative gradient and simulate the system using Newton's equations of motion.

$$\frac{d\mathbf{r}_i}{dt} = \mathbf{v}_i, \qquad m_i\frac{d\mathbf{v}_i}{dt} = \mathbf{F}_i = -\nabla_{\mathbf{r}_i}U(\mathbf{r})$$

Note that the kinetic and potential energies can change along the trajectory, while their sum $$H$$ is conserved.

A **macrostate** is what we can control or measure from outside: a few numbers such as the energy $$E$$, the volume $$V$$, and the atom count $$N$$. One macrostate is compatible with an enormous number of microstates, and the atoms run through them far too quickly for a gauge to follow.

How do we obtain a macroscopic quantity from these microstates? It is useful to distinguish the following two cases.

- **Average over microstates.** Pressure and energy work like this. Every microstate has a value, and we observe the mean.
- **Count microstates.** Entropy, temperature, and free energy work like this. They describe how many microstates there are or how probability is spread over them. A single snapshot of the atoms does not have an entropy.

### Pressure as an average

Let us work out the gauge reading. An atom with velocity $$v_x$$ bounces between two walls a distance $$\ell$$ apart. Each hit on the right wall transfers momentum $$2m\lvert v_x\rvert$$, and hits are separated by a time $$2\ell/\lvert v_x\rvert$$. The average force is their ratio, $$mv_x^2/\ell$$. Summing over atoms and dividing by the wall area gives

$$P = \frac{1}{V}\sum_{i=1}^{N} m\,v_{i,x}^2$$

We have expressed the pressure in terms of the velocities of the individual atoms. Here, we assumed an ideal gas. For interacting particles, we need an additional term accounting for the interatomic forces, called the virial.

A gas thermometer turns this into a temperature. The law $$PV = Nk_BT$$ defines $$T$$ from pressure and volume, where $$k_B$$ is Boltzmann's constant, which converts temperature to energy units. Comparing the two expressions, the average of $$mv_x^2$$ must be $$k_BT$$. Each direction of motion then carries kinetic energy $$\frac{1}{2}k_BT$$ on average, so **temperature measures how vigorously the atoms move**.

However, this argument relies on the ideal gas law. How do we define the temperature of a system in general, e.g., a crystal? In particular, why should a gas and a crystal in thermal equilibrium have the same temperature?

## Entropy: Counting Microstates

Two objects have the same temperature when no heat flows between them after we bring them into contact. To see what this means for the atoms, we need to know how two systems share their energy. Let us first describe a single box that is isolated from everything else. Its volume and its atoms are fixed, and Newton's equations conserve its energy. So the only microstates it can visit are those with the same $$E$$, $$V$$, and $$N$$. Let $$\Omega(E,V,N)$$ be their number.[^count] If we consider two boxes together, their numbers of microstates multiply. It is therefore convenient to take the logarithm, which adds up over the boxes. This is the entropy:

> **Boltzmann's entropy.**
>
> $$S = k_B\ln\Omega(E,V,N)$$
{: .block-definition }

The basic assumption of statistical mechanics is that an isolated box in equilibrium is equally likely to be in any of its $$\Omega$$ microstates. All the results below follow from this assumption.

### Temperature is a slope

Put two boxes in contact so that they can exchange energy, while the total stays fixed. If the first has energy $$E_1$$, the number of joint microstates is $$\Omega_1(E_1)\,\Omega_2(E-E_1)$$. Since all of them are equally likely, this product tells us how likely each split of the energy is.

For large systems, the splits we observe are concentrated around the one with the largest product. For example, we will see below that the number of microstates of an ideal gas of $$N$$ atoms grows as $$E^{3N/2}$$. For two such gases, a 55 : 45 split has $$(4 \times 0.55 \times 0.45)^{3N/2} = 0.99^{3N/2}$$ times as many microstates as an equal split. This ratio is 0.22 for 100 atoms, but only about $$10^{-65}$$ for 10,000 atoms. To find the split we will observe, we can therefore maximize the product. Setting the derivative of its logarithm to zero gives

$$\frac{\partial\ln\Omega_1}{\partial E_1} = \frac{\partial\ln\Omega_2}{\partial E_2}$$

So there is a quantity that becomes equal when energy can flow. In the laboratory, the quantity with this property is temperature. We therefore define it by this slope. The slope is large when a little energy opens up many new microstates, in which case the system tends to take up energy. This is how a cold system behaves, so the slope should correspond to the inverse of the temperature:

$$\beta = \frac{1}{k_BT} = \frac{\partial\ln\Omega}{\partial E}$$

Note that $$\beta$$ measures the *relative* increase in the number of accessible microstates per unit increase in energy. Transferring a small amount of energy from a hotter system to a colder one increases the total number of joint microstates, since the colder system has a larger $$\beta$$. The precise form $$1/k_BT$$ is chosen to agree with the gas thermometer, as we will verify in the next section.

The dataset in the introduction was described not only by a temperature but also by a pressure. Can we also define the pressure by counting? The same argument works for anything two systems can exchange. If a movable wall lets them exchange volume, the slope that becomes equal is

$$\frac{\partial\ln\Omega}{\partial V} = \beta P$$

Why does this slope contain the pressure, i.e., the push on the wall? Suppose that the wall of an isolated box slowly moves outward and increases the volume by $$dV$$. The atoms push the wall and do the work $$P\,dV$$, so their energy decreases by the same amount. It is a result of mechanics that such a slow change preserves the number of microstates. Hence, the gain from the larger volume cancels the loss from the lower energy, i.e., $$\frac{\partial\ln\Omega}{\partial V}\,dV = \beta\,P\,dV$$. The factor $$\beta$$ simply converts an energy into a change of $$\ln\Omega$$.

At equal temperature, equal slopes mean equal pressure. If the two systems exchange atoms, the slope is

$$\frac{\partial\ln\Omega}{\partial N} = -\beta\mu$$

which defines the **chemical potential** $$\mu$$. This is the least familiar of the three. It plays the role for atoms that temperature plays for energy. If we move one atom from the first system to the second, $$\ln\Omega_1 + \ln\Omega_2$$ changes by $$\beta(\mu_1 - \mu_2)$$. The minus sign in the definition therefore ensures that atoms flow from high $$\mu$$ to low $$\mu$$.

### Revisiting the ideal gas

We now have two definitions of pressure, kicks on a wall and a slope of $$\ln\Omega$$. They must give the same number. For atoms that ignore each other we can check. Each atom can be anywhere in the volume, which gives a factor $$V^N$$. The $$3N$$ velocity components must satisfy $$\sum\frac{1}{2}mv^2 = E$$, a sphere of radius proportional to $$\sqrt{E}$$ in $$3N$$ dimensions, which gives a factor of about $$E^{3N/2}$$ when $$N$$ is large:

$$\ln\Omega = N\ln V + \frac{3N}{2}\ln E + \text{const}$$

The two slopes are

$$\beta = \frac{3N}{2E}, \qquad \beta P = \frac{N}{V}$$

The first says $$E = \frac{3}{2}Nk_BT$$: each of the $$3N$$ directions of motion carries $$\frac{1}{2}k_BT$$. The second is $$PV = Nk_BT$$. Both match what we found from the kicks. Counting never mentioned a wall, a collision, or a force, and it still predicts the gauge.

## The Boltzmann Distribution

In practice, we are often interested in a subsystem of a much larger system. For example, when simulating a protein in water, how much of the surrounding water should we include in the simulation?

Suppose we explicitly simulate 1,000 water molecules at 300 K. By specifying the temperature, we are implicitly assuming that the molecules can exchange energy with their surroundings. Since the surroundings may contain on the order of $$10^{23}$$ molecules, their temperature remains approximately constant throughout the simulation.

Unlike the isolated system we considered above, the subsystem can now have different energies. What is the probability of observing a particular microstate of this subsystem?

### Sharing energy at random

To build some intuition, consider the following toy example. Initially, we assign 4 units of energy to each of 196 columns. At each iteration, we randomly select two columns and transfer one unit of energy from the first to the second if the first has any energy left. What would the distribution of energy look like after repeating this procedure?

{% include animation.liquid path="assets/img/blog/ens_energy_swaps.webp" still="assets/img/blog/ens_energy_swaps-still.webp" alt="Left: a field of 3D columns that starts flat and becomes very uneven, with many short columns and a few tall ones. Right: a histogram that starts as a single bar at four and spreads into a decaying exponential that follows a dashed curve." caption="Random swaps of energy between 196 columns. Everyone starts with the same share. The histogram becomes very close to a decaying exponential, because that is what most arrangements of the energy look like. The dashed curve is the exact answer from counting, and the bars scatter around it because there are only 196 columns." %}

Interestingly, although the average energy is still 4, the most common value is now zero, and about 59% of the columns have less energy than the average. To see why, consider a particular column. The more energy we assign to this column, the fewer ways there are to distribute the remaining energy among the other 195 columns. For the values shown here, each additional unit leaves only about 80% as many ways, so the probability decreases by a nearly constant factor. Consequently, even when all joint configurations are equally likely, the marginal distribution of the energy of a single column is highly nonuniform.

### From surroundings to an exponential

Now replace the column by our molecular system and the other columns by its surroundings. The total energy $$E_{\text{tot}}$$ is fixed. If our system is in one particular microstate $$\mathbf{x}$$, the surroundings have energy $$E_{\text{tot}}-H(\mathbf{x})$$. All joint microstates are equally likely, so the probability of $$\mathbf{x}$$ is proportional to the number of options left for the surroundings:

$$p(\mathbf{x}) \propto \Omega_{\text{env}}\bigl(E_{\text{tot}}-H(\mathbf{x})\bigr)$$

Here, we neglected the interaction energy between the system and its surroundings. This is reasonable if only a thin layer at the boundary feels the outside. It also answers our question about the protein. A protein interacts strongly with the water next to it, so we should explicitly simulate enough water that the protein does not feel the boundary. The rest only enters through its temperature.

The surroundings are huge, so $$H(\mathbf{x})$$ is a tiny change for them and a first-order expansion of the logarithm is enough:

$$\ln\Omega_{\text{env}}(E_{\text{tot}}-H) \approx \ln\Omega_{\text{env}}(E_{\text{tot}}) - \beta H$$

Recall that the derivative in the second term is precisely $$\beta$$ of the surroundings. Hence, we can characterize the effect of the surroundings on the distribution of the subsystem by a single scalar. Exponentiating both sides, we obtain the **Boltzmann distribution**.

> **Boltzmann distribution.** A system that exchanges energy with large surroundings at temperature $$T$$ has
>
> $$p(\mathbf{x}) = \frac{1}{Z}e^{-\beta H(\mathbf{x})}, \qquad Z = \int e^{-\beta H(\mathbf{x})}d\mathbf{x}$$
{: .block-lemma }

The normalization constant $$Z$$ is called the **partition function**.

Does this mean that our system most likely has almost no energy, like the columns? Note that $$p(\mathbf{x})$$ is the probability of a single microstate. A column has exactly one state for each energy, whereas a system of many atoms has $$\Omega(E)$$ microstates with energy $$E$$. To obtain the probability of the energy, we need to add them up.

$$p(E) \propto \Omega(E)\,e^{-\beta E}$$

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

If you are familiar with energy-based models, you might think of $$Z$$ as a normalization constant that we would like to avoid computing. In statistical mechanics, computing this quantity is often the main objective. To see why, recall that the Boltzmann distribution belongs to the **exponential family**, with sufficient statistic $$H$$ and natural parameter $$-\beta$$. We can therefore compute the moments of the energy by differentiating $$\ln Z$$.

### First derivatives give macroscopic values

Differentiating $$\ln Z$$ gives the average energy, $$-\partial\ln Z/\partial\beta = \langle H\rangle$$. The entropy of a distribution is $$S = -k_B\langle\ln p\rangle$$, which reduces to $$k_B\ln\Omega$$ when all $$\Omega$$ microstates are equally likely. Inserting $$\ln p = -\beta H-\ln Z$$ gives

$$-k_BT\ln Z = \langle H\rangle - TS$$

This defines the **Helmholtz free energy** $$F$$. Given samples from the Boltzmann distribution, it is straightforward to estimate the average energy. On the other hand, estimating $$\ln Z$$ is difficult since evaluating the unnormalized density of a sample still leaves its normalization constant unknown. In many applications, we are interested in the difference in free energy between two systems.

For example, the two systems can be two sets of configurations of the same protein, e.g., folded and unfolded. Let $$Z_A$$ denote the integral of $$e^{-\beta H}$$ over a set $$A$$. The probability of observing the protein in this set is $$P(A) = Z_A/Z$$, and hence

$$F_B - F_A = -k_BT\ln\frac{Z_B}{Z_A} = -k_BT\ln\frac{P(B)}{P(A)}$$

The normalization constant $$Z$$ cancels. A difference in free energy tells us how much more likely one set is than the other.

### Why do we call it free energy?

In the laboratory, a drop in $$F$$ is the most work we can extract from a system at fixed temperature. What does this have to do with a normalizer? To do work, we need to change the system from outside, e.g., by moving a wall or stretching a molecule. This changes the energy function $$H$$ itself. As an example, consider a particle in a bowl $$U = \frac{1}{2}\kappa x^2$$. If we stiffen the bowl from $$\kappa$$ to $$\kappa + d\kappa$$, the energy of a particle at $$x$$ increases by $$\frac{1}{2}x^2 d\kappa$$ even if the particle does not move.

The average energy $$\langle H\rangle = \int p\,H\,d\mathbf{x}$$ has two factors, so it can change in two ways:

$$d\langle H\rangle = \underbrace{\int p\,dH\,d\mathbf{x}}_{\text{work we do}} + \underbrace{\int H\,dp\,d\mathbf{x}}_{\text{heat we add}}$$

**Work** changes the energy of the microstates while the atoms stay where they are. **Heat** moves probability between microstates of fixed energy. For the Boltzmann distribution, the heat term equals $$T\,dS$$. This is the definition of entropy that nineteenth-century physicists used, long before anyone counted microstates.[^clausius] At fixed temperature, what remains is the work:

$$\text{work we do} = d\langle H\rangle - T\,dS = d\bigl(\langle H\rangle - TS\bigr) = dF$$

This is the work we do on the system. The work we can extract has the opposite sign, so if $$F$$ drops by 3 joules, the system delivers 3 joules to us. In this sense, $$F$$ is the part of the energy that is free to become work, and the rest is exchanged as heat. This holds when we change the system so slowly that it stays in equilibrium. When we go faster, some work is wasted. The post on [Jarzynski's equality](/blog/2026/path-measures-generative-models/) starts from there and shows how to estimate differences of $$F$$ anyway.

### Second derivatives give responses

First derivatives gave us averages. The next derivative tells us about the spread around them. The second derivative of $$\ln Z$$ with respect to $$\beta$$ is the variance of the energy. It is also, up to constants, the change of the average energy with temperature, which is the **heat capacity**:

> **Fluctuation and response.**
>
> $$C_V = \frac{\partial\langle H\rangle}{\partial T} = \frac{\mathrm{Var}(H)}{k_BT^2}$$
{: .block-lemma }

Why should the fluctuations of the energy at one temperature tell us about its value at another? When we lower $$\beta$$, the microstates with high energy gain probability relative to those with low energy. If the energy fluctuates a lot, there are many such microstates to shift the probability to, so the average changes a lot. If all the microstates had the same energy, changing $$\beta$$ would have no effect.

This is an interesting result from the perspective of sampling. To estimate how the average energy changes with temperature, we might initially consider running simulations at several different temperatures. The above identity tells us that it suffices to estimate the variance of the energy at a *single* temperature. Similarly, we can estimate the compressibility from the fluctuations of the volume in the NPT ensemble, since $$-\partial\langle V\rangle/\partial P = \beta\,\mathrm{Var}(V)$$.

{% include figure.liquid loading="eager" path="assets/img/blog/ens_fluctuations.svg" alt="Left: energy distributions for 10, 100, and 1000 atoms, each narrower than the last. Right: heat capacity against temperature. A line from heating the box passes through points computed from energy fluctuations." class="img-fluid rounded" zoomable=true caption="(a) Exact energy distribution of a gas without forces at fixed temperature. The relative spread shrinks as \(1/\sqrt{N}\). Curves are scaled to the same height. (b) Heat capacity of the 40-atom NVT box, computed in two ways. The line is the slope of the average energy as we raise the temperature. The points use only the energy fluctuations at a single temperature, with standard errors from six runs." %}

Panel (a) shows the distribution $$p(E)$$ from the previous section, with its peak near the average. As we increase the number of atoms, the peak becomes sharper. This explains why gauges look steady and why the choice of ensemble often does not matter for large systems. With $$10^{23}$$ atoms, the energy at fixed temperature varies by only a few parts in $$10^{12}$$, so we obtain nearly the same averages per atom whether we fix $$T$$ or $$E$$. This does not apply to the fluctuations themselves. In the NVE ensemble, the variance of $$H$$ is zero for any number of atoms, so we need NVT samples to use the above identity.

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

An ensemble is a distribution, and a simulation has to sample it. The macroscopic average is then estimated by an average over the samples, usually along one long trajectory. This works only if the trajectory visits microstates with the right frequencies.

Newton's equations conserve energy, so plain molecular dynamics can only sample NVE. To reach the other ensembles, we have to imitate the surroundings.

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

Thermostats also change the motion itself. Friction slows diffusion, for example. When rates or transport matter, a common practice is to equilibrate with a thermostat and then measure in NVE, or to use very weak coupling.

### Barostats and Monte Carlo

For NPT, the volume has to fluctuate as well. A **barostat** does for volume what a thermostat does for energy: it makes the box size a moving variable, like the lid in our NPT box. The same warning applies. The Berendsen barostat relaxes the pressure smoothly toward its target, and the volume then fluctuates too little (<span id="cite-gromacs2026"></span>[GROMACS, 2026](#ref-gromacs2026)). The method of <span id="cite-parrinello1981"></span>[Parrinello and Rahman (1981)](#ref-parrinello1981) instead gives the box its own equation of motion. Together with a suitable thermostat, it samples NPT.

For $$\mu$$VT, atoms have to appear and disappear, and no equation of motion does this naturally. **Monte Carlo** drops the dynamics and proposes random changes instead. Suppose that each move and its reverse are equally likely to be proposed, e.g., shifting an atom by a random displacement. The Metropolis rule accepts a change in energy $$\Delta U$$ with probability $$\min(1,e^{-\beta\Delta U})$$ (<span id="cite-metropolis1953"></span>[Metropolis et al., 1953](#ref-metropolis1953)), which makes the Boltzmann distribution stationary. If one direction is proposed more often than the other, we need to correct for this by multiplying the exponential by the ratio of the two proposal probabilities. With this correction, a move can be anything, including inserting or deleting an atom, provided that we also account for the change of the weight with $$N$$. The post on [gas adsorption](/blog/2026/adsorption-gcmc-classical-dft/) shows how this works.

## What a Generative Model Learns

Let us return to the example of a molecular dataset generated in the NVT ensemble at 300 K. Assuming that the simulation has equilibrated and explored the relevant states, the density of the microstates is proportional to $$e^{-\beta H}$$ for the corresponding value of $$\beta$$.

In practice, we often train a generative model using only the positions of the atoms. What distribution are we modeling in this case? Since $$H$$ is the sum of the kinetic and potential energies, the Boltzmann distribution factorizes into a Gaussian distribution over the velocities and the following distribution over the positions.

$$p(\mathbf{r}) = \frac{1}{Z_r}e^{-\beta U(\mathbf{r})}$$

This is exactly the form of an energy-based model, where the energy is given by the potential energy function up to a multiplicative constant.

The connection to score-based generative models becomes more apparent if we take the gradient of the log density with respect to the positions.

$$\nabla\ln p(\mathbf{r}) = -\beta\nabla U(\mathbf{r}) = \beta\,\mathbf{F}(\mathbf{r})$$

In other words, the score of the equilibrium distribution is simply the force divided by $$k_BT$$. For a diffusion model, this correspondence holds at zero noise.

How about the dataset in the introduction, which was generated at 300 K and 1 bar? In the NPT ensemble, the size of the box varies from one sample to another. Hence, the positions alone do not specify a sample, and the model should generate the volume together with the positions.

$$p(\mathbf{r}, V) \propto e^{-\beta\,(U(\mathbf{r};V)\,+\,PV)}$$

Note that the parameters $$T$$, $$P$$, and $$\mu$$ determine the distribution we are trying to learn. A model trained at 300 K does not describe 400 K. If the energy function is known, its samples can be reweighted by $$e^{-(\beta'-\beta)U}$$, which works while the two distributions overlap.

Suppose that our generative model reproduces the average energy of the reference simulation. Can we also use it to predict the heat capacity? As we saw in the thermostat example, matching the mean does not guarantee that the variance is correct. To estimate the heat capacity, we need to reproduce the fluctuations in energy as well.

Also note that the formula contains the variance of the total energy, whereas a model of the positions only gives us the potential energy $$U$$. Since the velocities are independent of the positions, we can add their known contribution.

$$C_V = \frac{3}{2}Nk_B + \frac{\mathrm{Var}(U)}{k_BT^2}$$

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
- <span id="ref-parrinello1981"></span>Parrinello, M. & Rahman, A. (1981). Polymorphic transitions in single crystals: A new molecular dynamics method. [J. Appl. Phys. 52, 7182](https://doi.org/10.1063/1.328693). <a href="#cite-parrinello1981" class="reversefootnote" role="doc-backlink">↩</a>
- <span id="ref-gromacs2026"></span>GROMACS. (2026). Molecular dynamics: pressure coupling. [Reference manual](https://manual.gromacs.org/current/reference-manual/algorithms/molecular-dynamics.html#pressure-coupling). <a href="#cite-gromacs2026" class="reversefootnote" role="doc-backlink">↩</a>

[^count]: Positions and velocities are continuous, so "number" means phase-space volume in a thin energy shell, measured in units of $$h^{3N}$$ and divided by $$N!$$ for identical atoms. These constants shift $$\ln\Omega$$ and do not affect slopes in $$E$$ or $$V$$. They do matter when $$N$$ changes, so the weight for $$\mu$$VT must be read with the measure $$d\mathbf{r}\,d\mathbf{p}/(N!\,h^{3N})$$, where $$\mathbf{p}=m\mathbf{v}$$.

[^bussi]: Rescaling can be repaired. Stochastic velocity rescaling (<span id="cite-bussi2007"></span>[Bussi et al., 2007](#ref-bussi2007)) draws the target kinetic energy at random from the correct distribution.

[^clausius]: Since $$\int dp\,d\mathbf{x}=0$$, differentiating $$S=-k_B\int p\ln p\,d\mathbf{x}$$ gives $$dS=-k_B\int \ln p\,dp\,d\mathbf{x}$$. Inserting $$\ln p=-\beta H-\ln Z$$ gives $$dS = k_B\beta\int H\,dp\,d\mathbf{x}$$, which is the heat divided by $$T$$.

[^liouville]: More precisely, Newton's equations also preserve volume in the space of positions and velocities (Liouville's theorem). A density that is a function of $$H$$ alone therefore stays the same.
