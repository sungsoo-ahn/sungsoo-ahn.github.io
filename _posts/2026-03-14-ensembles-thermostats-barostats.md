---
layout: post
title: "From Atoms to Temperature: Ensembles for ML Researchers"
date: 2026-03-14
last_updated: 2026-12-29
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

A pressure gauge on a box of gas shows one steady number. Nothing inside the box is steady. Atoms fly around, and each one that hits the wall gives it a small kick. The gauge reading is what these kicks add up to.

{% include animation.liquid path="assets/img/blog/ens_pressure.webp" still="assets/img/blog/ens_pressure-still.webp" alt="Left: a glass box of small moving atoms with a teal wall on the right. Top right: separate spikes, one for each atom that hits the wall. Bottom right: the average push per area, which jumps at first and then settles near a dashed line." caption="One box, two descriptions. Atoms are colored by kinetic energy, from purple (slow) to amber (fast). Top: the kick from each atom that hits the teal wall. Bottom: the average push per unit area so far. With 150 atoms it still wobbles around the predicted value \(Nk_BT/V\). With \(10^{23}\) atoms, no gauge could see the wobble." %}

The kicks are the **microscopic** description: positions, velocities, forces. The gauge reading is the **macroscopic** one: pressure, temperature, free energy. Statistical mechanics is the dictionary between the two. This post builds the dictionary entry by entry. Each macroscopic quantity gets its laboratory definition, its atomic definition, and the reason they agree.

If you train models on molecular simulations, you use this dictionary whether you know it or not. Your data points are microscopic. The labels NVT or NPT in the dataset description are macroscopic, and they tell you which probability distribution the data came from. We will see where these distributions come from, how simulations sample them, and what a generative model learns from the samples. Good textbooks for more depth are <span id="cite-frenkel2001"></span>[Frenkel and Smit (2001)](#ref-frenkel2001) and <span id="cite-tuckerman2010"></span>[Tuckerman (2010)](#ref-tuckerman2010).

## Building Intuition: One Box, Two Descriptions

A **microstate** is everything about the atoms at one instant: the positions $$\mathbf{r}$$ and velocities $$\mathbf{v}$$ of all $$N$$ atoms. We write $$\mathbf{x} = (\mathbf{r},\mathbf{v})$$. Its energy is kinetic plus potential:

$$H(\mathbf{x}) = \sum_{i=1}^{N}\frac{1}{2}m_i\lVert\mathbf{v}_i\rVert^2 + U(\mathbf{r})$$

A **macrostate** is what we can control or measure from outside: a few numbers such as the energy $$E$$, the volume $$V$$, and the atom count $$N$$. One macrostate is compatible with an enormous number of microstates.

There are two ways to get from atoms to a macroscopic number, and it helps to keep them apart:

- **Average over microstates.** Pressure and energy work like this. Every microstate has a value, and we observe the mean.
- **Count microstates.** Entropy, temperature, and free energy work like this. They describe how many microstates there are or how probability is spread over them. A single snapshot of the atoms does not have an entropy.

### Pressure as an average

Let us work out the gauge reading. An atom with velocity $$v_x$$ bounces between two walls a distance $$\ell$$ apart. Each hit on the right wall transfers momentum $$2m\lvert v_x\rvert$$, and hits are separated by a time $$2\ell/\lvert v_x\rvert$$. The average force is their ratio, $$mv_x^2/\ell$$. Summing over atoms and dividing by the wall area gives

$$P = \frac{1}{V}\sum_{i=1}^{N} m\,v_{i,x}^2$$

The left side is what the gauge shows. The right side needs only velocities. This is for atoms that ignore each other; forces between atoms add a term, called the virial.

A gas thermometer turns this into a temperature. The law $$PV = Nk_BT$$ defines $$T$$ from pressure and volume, where $$k_B$$ is Boltzmann's constant, which converts temperature to energy units. Comparing the two expressions, the average of $$mv_x^2$$ must be $$k_BT$$. Each direction of motion then carries kinetic energy $$\frac{1}{2}k_BT$$ on average, so **temperature measures how vigorously the atoms move**.

This is a useful reading, but it is not yet a definition. Why should two objects in contact end up with the same average kinetic energy per atom, even when one is a gas and the other a crystal? To answer, we need to count.

## Entropy: Counting Microstates

Let $$\Omega(E,V,N)$$ be the number of microstates with the given energy, volume, and atom count.[^count] The entropy is its logarithm:

> **Boltzmann's entropy.**
>
> $$S = k_B\ln\Omega(E,V,N)$$
{: .block-definition }

The basic assumption of statistical mechanics is that an isolated box in equilibrium is equally likely to be in any of its $$\Omega$$ microstates. All the results below follow from this assumption.

### Temperature is a slope

Put two boxes in contact so that they can exchange energy, while the total stays fixed. If the first has energy $$E_1$$, the number of joint microstates is $$\Omega_1(E_1)\,\Omega_2(E-E_1)$$. Since all of them are equally likely, we will almost surely find the split of energy with the largest product. Setting the derivative of its logarithm to zero gives

$$\frac{\partial\ln\Omega_1}{\partial E_1} = \frac{\partial\ln\Omega_2}{\partial E_2}$$

So there is a quantity that becomes equal when energy can flow. In the laboratory, the quantity with this property is temperature. We therefore define it by this slope:

$$\beta = \frac{1}{k_BT} = \frac{\partial\ln\Omega}{\partial E}$$

In words, $$\beta$$ says how many more options a system gains per unit of energy. A cold system gains many, a hot one few. Energy flows from hot to cold because the cold side gains more options than the hot side loses.

The same argument works for anything two systems can exchange. If a movable wall lets them exchange volume, the slope that becomes equal is

$$\frac{\partial\ln\Omega}{\partial V} = \beta P$$

At equal temperature, this means equal pressure. If they exchange atoms, the slope is

$$\frac{\partial\ln\Omega}{\partial N} = -\beta\mu$$

which defines the **chemical potential** $$\mu$$. This is the least familiar of the three. It plays the role for atoms that temperature plays for energy: atoms flow from high $$\mu$$ to low $$\mu$$.

### Does counting agree with the gauge?

We now have two definitions of pressure, kicks on a wall and a slope of $$\ln\Omega$$. They must give the same number. For atoms that ignore each other we can check. Each atom can be anywhere in the volume, which gives a factor $$V^N$$. The $$3N$$ velocity components must satisfy $$\sum\frac{1}{2}mv^2 = E$$, a sphere of radius proportional to $$\sqrt{E}$$ in $$3N$$ dimensions, which gives a factor of about $$E^{3N/2}$$ when $$N$$ is large:

$$\ln\Omega = N\ln V + \frac{3N}{2}\ln E + \text{const}$$

The two slopes are

$$\beta = \frac{3N}{2E}, \qquad \beta P = \frac{N}{V}$$

The first says $$E = \frac{3}{2}Nk_BT$$: each of the $$3N$$ directions of motion carries $$\frac{1}{2}k_BT$$. The second is $$PV = Nk_BT$$. Both match what we found from the kicks. Counting never mentioned a wall, a collision, or a force, and it still predicts the gauge.

## The Boltzmann Distribution

Real systems are rarely isolated. A protein sits in water, and the water sits in a room. We want to simulate the small part and summarize the rest by a few numbers.

### Sharing energy at random

Here is the smallest version of the problem. Take 196 columns and give each one 4 units of energy. Then repeat one move: a random column gives one unit to another random column. The rule favors nobody. What happens?

{% include animation.liquid path="assets/img/blog/ens_energy_swaps.webp" still="assets/img/blog/ens_energy_swaps-still.webp" alt="Left: a field of 3D columns that starts flat and becomes very uneven, with many short columns and a few tall ones. Right: a histogram that starts as a single bar at four and spreads into a decaying exponential that follows a dashed curve." caption="Random swaps of energy between 196 columns. Everyone starts with the same share. The histogram becomes a decaying exponential, because that is what most arrangements of the energy look like. The dashed curve is the exact answer from counting, and the bars scatter around it because there are only 196 columns." %}

Equality does not last. Most columns become poor and a few become rich. The reason is counting. Follow one column and treat the others as its surroundings. When our column holds much energy, little is left for the others, and they have fewer ways to share it. High energy in one place is unlikely because it takes options away from everything else.

### From surroundings to an exponential

Now replace the column by our molecular system and the other columns by its surroundings. The total energy $$E_{\text{tot}}$$ is fixed. If our system is in one particular microstate $$\mathbf{x}$$, the surroundings have energy $$E_{\text{tot}}-H(\mathbf{x})$$. All joint microstates are equally likely, so the probability of $$\mathbf{x}$$ is proportional to the number of options left for the surroundings:

$$p(\mathbf{x}) \propto \Omega_{\text{env}}\bigl(E_{\text{tot}}-H(\mathbf{x})\bigr)$$

The surroundings are huge, so $$H(\mathbf{x})$$ is a tiny change for them and a first-order expansion of the logarithm is enough:

$$\ln\Omega_{\text{env}}(E_{\text{tot}}-H) \approx \ln\Omega_{\text{env}}(E_{\text{tot}}) - \beta H$$

The slope is the $$\beta$$ of the surroundings. Everything we need to know about the room, the water, and the walls has been reduced to one number. Exponentiating gives the most important formula in the subject:

> **Boltzmann distribution.** A system that exchanges energy with large surroundings at temperature $$T$$ has
>
> $$p(\mathbf{x}) = \frac{1}{Z}e^{-\beta H(\mathbf{x})}, \qquad Z = \int e^{-\beta H(\mathbf{x})}d\mathbf{x}$$
{: .block-lemma }

This also shows what temperature means in a simulation. It is not a property that we compute from the atoms. It is a property of the surroundings that we impose, and the kinetic energy of the atoms follows from it.

### Four kinds of walls

If the walls also let volume or atoms through, the surroundings lose those as well. The same expansion picks up one term for each quantity, with the slopes we found above:

$$p(\mathbf{x},V,N) \propto e^{-\beta\,(H(\mathbf{x})\,+\,PV\,-\,\mu N)}$$

The standard **ensembles** differ only in which exchanges the walls allow, so each one keeps only some of these terms. Their names list what is held fixed.

A sealed box is NVE: nothing passes, and all microstates with $$H=E$$ are equally likely. If only energy passes, we get NVT with the weight $$e^{-\beta H}$$ from before. A lid that also lets the volume change gives NPT, with $$e^{-\beta(H+PV)}$$. Open sides that let energy and atoms through give $$\mu$$VT, with $$e^{-\beta(H-\mu N)}$$.

{% include animation.liquid path="assets/img/blog/ens_four_boxes.webp" still="assets/img/blog/ens_four_boxes-still.webp" alt="Four animated boxes of atoms. The sealed box has a flat energy line. The box on a warm floor has a jittering energy line. The third box has a teal lid that moves up and down, with a jittering volume line. The fourth has open sides through which atoms enter and leave, with a stepped atom count." caption="Simulations of the four ensembles with atoms that repel each other. Below each box is the quantity its walls let through. A sealed box keeps its energy. A warm floor lets the energy vary. A movable lid lets the volume vary. Open sides let the number of atoms vary. The dashed line is the average over the clip." %}

Each microscopic exchange thus trades a fixed quantity for a fluctuating one. When $$E$$ stops being fixed, $$T$$ takes over its role as the control knob.

What keeps the lid from falling to the floor in the NPT box? The factor $$e^{-\beta PV}$$ favors small volumes, and for a gas without forces, energy does not depend on volume at all. The answer is again counting. A larger box has more room, so there are more microstates, by a factor $$V^N$$. The volume settles where the two effects balance:

$$p(V) \propto V^N e^{-\beta PV} \quad\Rightarrow\quad \langle V\rangle \approx \frac{Nk_BT}{P}$$

The push of a gas against its lid is entropy at work. At the level of atoms, the same push is the kicks from the first figure.

## The Partition Function Is the Dictionary

The normalizer $$Z$$ looks like a nuisance. It turns out to contain every macroscopic quantity we have met. Machine learning has a name for this structure: the ensembles are **exponential families**. The energy $$H$$ is a sufficient statistic, $$\beta$$ is its natural parameter up to a sign, and $$\ln Z$$ is the log-partition function, whose derivatives give the moments.

### First derivatives give macroscopic values

Differentiating $$\ln Z$$ gives the average energy, $$-\partial\ln Z/\partial\beta = \langle H\rangle$$. The entropy of a distribution is $$S = -k_B\langle\ln p\rangle$$, which reduces to $$k_B\ln\Omega$$ when all $$\Omega$$ microstates are equally likely. Inserting $$\ln p = -\beta H-\ln Z$$ gives

$$-k_BT\ln Z = \langle H\rangle - TS$$

This combination is the **Helmholtz free energy** $$F$$. In the laboratory, a drop in $$F$$ is the most work we can extract from a system at fixed temperature. In the language of atoms, $$F$$ is the logarithm of a normalizer. That is why free-energy calculations are hard: energies are averages, which samples can estimate, but $$\ln Z$$ is not an average of any function we can evaluate on a snapshot. Only differences are accessible, and the post on [Jarzynski's equality](/blog/2026/path-measures-generative-models/) is about estimating them.

### Second derivatives give responses

The second derivative of $$\ln Z$$ with respect to $$\beta$$ is the variance of the energy. It is also, up to constants, the change of the average energy with temperature, which is the **heat capacity**:

> **Fluctuation and response.**
>
> $$C_V = \frac{\partial\langle H\rangle}{\partial T} = \frac{\mathrm{Var}(H)}{k_BT^2}$$
{: .block-lemma }

The left side is a laboratory experiment: add heat and watch the thermometer. The right side needs no heating. We leave the box alone at one temperature and watch its energy jitter. A system whose energy wanders a lot is one that can absorb a lot of heat. The same holds for the lid: the jitter of the volume tells us how compressible the box is, $$-\partial\langle V\rangle/\partial P = \beta\,\mathrm{Var}(V)$$.

{% include figure.liquid loading="eager" path="assets/img/blog/ens_fluctuations.svg" alt="Left: energy distributions for 10, 100, and 1000 atoms, each narrower than the last. Right: heat capacity against temperature. A line from heating the box passes through points computed from energy fluctuations." class="img-fluid rounded" zoomable=true caption="(a) Exact energy distribution of a gas without forces at fixed temperature. The relative spread shrinks as \(1/\sqrt{N}\). Curves are scaled to the same height. (b) Heat capacity of the 40-atom NVT box, computed in two ways. The line is the slope of the average energy as we raise the temperature. The points use only the energy fluctuations at a single temperature, with standard errors from six runs." %}

Panel (a) explains why gauges look steady and why the choice of ensemble often does not matter for large systems. With $$10^{23}$$ atoms, energy at fixed temperature varies by about one part in $$10^{12}$$, so fixing $$T$$ and fixing $$E$$ describe the same thing. With the hundreds or thousands of atoms in a simulation, the fluctuations are visible, and they carry information.

### Work and heat

One more pair of words has a clear microscopic meaning. The average energy $$\langle H\rangle = \int p\,H\,d\mathbf{x}$$ can change in two ways:

$$d\langle H\rangle = \underbrace{\int p\,dH\,d\mathbf{x}}_{\text{work}} + \underbrace{\int H\,dp\,d\mathbf{x}}_{\text{heat}}$$

**Work** changes the energy of the microstates while the atoms stay where they are. **Heat** moves probability between microstates of fixed energy. For the Boltzmann distribution, the second term equals $$T\,dS$$. This is the definition of entropy that nineteenth-century physicists used, long before anyone counted microstates.[^clausius]

### The dictionary

| Quantity | In the laboratory | In terms of atoms |
|---|---|---|
| Energy $$E$$ | heat and work put in | $$\langle H\rangle$$ |
| Pressure $$P$$ | push on a wall per area | average of kicks; $$k_BT\,\partial\ln\Omega/\partial V$$ |
| Temperature $$T$$ | equal after contact | $$1/k_BT = \partial\ln\Omega/\partial E$$ |
| Entropy $$S$$ | rises by heat added divided by $$T$$ | $$-k_B\langle\ln p\rangle$$ |
| Free energy $$F$$ | most work at fixed $$T$$ | $$-k_BT\ln Z$$ |
| Heat capacity $$C_V$$ | heat needed per degree | $$\mathrm{Var}(H)/k_BT^2$$ |

## Sampling an Ensemble

An ensemble is a distribution, and a simulation has to sample it. The macroscopic average is then estimated by an average over the samples, usually along one long trajectory. This works only if the trajectory visits microstates with the right frequencies.

Newton's equations conserve energy, so plain molecular dynamics can only sample NVE. To reach NVT, we have to imitate the surroundings. An algorithm that does so is called a **thermostat**. The two best-known ones are different in spirit:

- **Langevin dynamics** adds friction and random kicks, as if invisible solvent atoms were hitting ours:

  $$m\,d\mathbf{v} = \mathbf{F}\,dt - \gamma m\mathbf{v}\,dt + \sqrt{2\gamma mk_BT}\,d\mathbf{w}$$

  Friction removes energy and noise returns it. The [Fokker-Planck equation](/blog/2026/fokker-planck-equation/) shows that $$e^{-\beta H}$$ is the stationary distribution.
- **Nosé-Hoover** (<span id="cite-nose1984"></span>[Nosé, 1984](#ref-nose1984); <span id="cite-hoover1985"></span>[Hoover, 1985](#ref-hoover1985)) uses no noise. It adds one variable that acts as adjustable friction. The friction rises when the atoms are too fast and becomes negative when they are too slow.

The smallest possible test is one particle in a bowl, $$U = \frac{1}{2}x^2$$ with $$m = k_BT = 1$$. The target is a round Gaussian in position and velocity:

{% include animation.liquid path="assets/img/blog/ens_thermostats.webp" still="assets/img/blog/ens_thermostats-still.webp" alt="Three panels of velocity against position over a round shaded target. Left: the particle follows a single circle. Middle: it fills a thin closed band. Right: it fills the whole shaded disk." caption="One particle in a bowl, with velocity against position. Shading shows the Boltzmann distribution. Plain dynamics (NVE) stays on a ring of constant energy. Nosé-Hoover, from this starting point, stays in a thin band. Langevin dynamics covers the distribution." %}

The middle panel deserves attention. A thermometer that reads the average kinetic energy is perfectly satisfied with Nosé-Hoover here: in this run $$\langle v^2\rangle = 1.00$$, exactly as it should be. Yet the particle never visits the center or the outer region, and $$\langle x^2\rangle$$ is $$0.78$$ instead of $$1$$. **A correct macroscopic reading does not prove a correct microscopic distribution.** Larger, more chaotic systems usually do not get stuck like this, and Nosé-Hoover is widely used for them, but the lesson remains. The average is one number, and the ensemble is a whole distribution.

A **barostat** does for volume what a thermostat does for energy: it makes the box size a moving variable, like the lid in our NPT box. **Monte Carlo** drops the dynamics and proposes random changes instead. The Metropolis rule accepts a change in energy $$\Delta U$$ with probability $$\min(1,e^{-\beta\Delta U})$$ (<span id="cite-metropolis1953"></span>[Metropolis et al., 1953](#ref-metropolis1953)). Since a move can be anything, including inserting or deleting an atom, this is the usual way to sample $$\mu$$VT. The post on [gas adsorption](/blog/2026/adsorption-gcmc-classical-dft/) uses it. An appendix shows how a thermostat or a barostat can hold the right average and still miss the ensemble.

## What a Generative Model Learns

We can now read a dataset description such as "NVT, 300 K" with new eyes. It says that the data points are draws from $$e^{-\beta H}$$ at one particular $$\beta$$, provided that the simulation ran long enough to forget its start and to visit all relevant states.

**The model learns positions.** The energy $$H$$ is a sum of kinetic and potential terms, so the Boltzmann distribution splits into two independent factors. Velocities are Gaussian. Positions follow

$$p(\mathbf{r}) = \frac{1}{Z_r}e^{-\beta U(\mathbf{r})}$$

This is an energy-based model whose energy function is given by nature. A generative model trained on equilibrium configurations approximates this density.

**Its score is a force.** Taking the gradient of the logarithm removes the normalizer:

$$\nabla\ln p(\mathbf{r}) = -\beta\nabla U(\mathbf{r}) = \beta\,\mathbf{F}(\mathbf{r})$$

At zero noise, the score function of an ideal diffusion model is the physical force on the atoms divided by $$k_BT$$. The microscopic force and the statistical score are the same field in different units.

**It has a temperature.** The parameters $$T$$, $$P$$, and $$\mu$$ are part of the target distribution, not metadata. A model trained at 300 K does not describe 400 K. If the energy function is known, its samples can be reweighted by $$e^{-(\beta'-\beta)U}$$, which works while the two distributions overlap.

**What it can predict depends on the kind of quantity.** Averages, such as the energy or the typical structure, need only good samples. Responses, such as the heat capacity, are stricter because they also need the right fluctuations. A model can match the average energy and still be too narrow or too broad. The thermostat example showed the same failure, and comparing the energy distribution with a reference simulation is a simple test for it.

Free-energy differences need the relative probabilities of states, or a density. Rates and diffusion constants need the dynamics, and equilibrium samples are not enough for them.

A model that also provides its own density $$q(\mathbf{r})$$ can go further. Weighting each sample by $$e^{-\beta U(\mathbf{r})}/q(\mathbf{r})$$ corrects its errors, and the average weight estimates $$Z_r$$ and therefore the free energy. This is the idea of Boltzmann generators (<span id="cite-noe2019"></span>[Noé et al., 2019](#ref-noe2019)). It closes the loop of this post: a model of microstates returns a macroscopic number.

## Conclusion

Macroscopic quantities come from atoms in two ways. Some are averages, like the kicks that make up pressure. Others are counts, like entropy, and temperature is the slope of a count. Because the surroundings of a system lose options when the system takes energy, microstates are weighted by $$e^{-\beta H}$$, and different walls give different ensembles. The normalizer of this distribution holds the dictionary: its logarithm is the free energy, its first derivatives are the averages, and its second derivatives tell us how the system responds. When we sample an ensemble, with a thermostat or with a neural network, matching the average is only the first test. The distribution is what counts.

## Appendix: Right Average, Wrong Ensemble

The simplest thermostat rescales all velocities after each step so that the kinetic energy matches $$T$$ exactly. In a true NVT box the kinetic energy fluctuates, so this samples something else. Stochastic velocity rescaling (<span id="cite-bussi2007"></span>[Bussi et al., 2007](#ref-bussi2007)) repairs it by drawing the target kinetic energy at random from the correct distribution.

The same can happen to the volume. The Berendsen barostat relaxes the pressure smoothly toward its target, and the volume then fluctuates too little (<span id="cite-gromacs2026"></span>[GROMACS, 2026](#ref-gromacs2026)). The method of <span id="cite-parrinello1981"></span>[Parrinello and Rahman (1981)](#ref-parrinello1981) instead gives the box its own equation of motion. Together with a suitable thermostat, it samples NPT.

Thermostats also change the motion itself. Friction slows diffusion, for example. When rates or transport matter, a common practice is to equilibrate with a thermostat and then measure in NVE, or to use very weak coupling.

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

[^clausius]: Since $$\int dp\,d\mathbf{x}=0$$, differentiating $$S=-k_B\int p\ln p\,d\mathbf{x}$$ gives $$dS=-k_B\int \ln p\,dp\,d\mathbf{x}$$. Inserting $$\ln p=-\beta H-\ln Z$$ gives $$dS = k_B\beta\int H\,dp\,d\mathbf{x}$$, which is the heat divided by $$T$$.
