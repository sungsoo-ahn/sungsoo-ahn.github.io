---
layout: post
title: "Filling a Pore: Gas Adsorption for ML Researchers"
date: 2026-05-21
last_updated: 2026-12-29
description: "How much gas fits in a pore? Isotherms, grand canonical Monte Carlo, classical DFT, and what a machine learning model should predict."
post_type: tutorial
editorial_status: human-reviewed
authors: ["Sungsoo Ahn"]
order: 1
series: ml-for-science
series_title: "ML for Science Foundations"
series_description: "A guided route through scientific ML topics: quantum chemistry, equivariant molecular models, electrocatalysis, and protein design."
series_order: 5
categories: [materials-science]
tags: [adsorption, grand-canonical-monte-carlo, classical-density-functional-theory, molecular-simulation, machine-learning]
toc:
  sidebar: left
related_posts: false
---

<p style="color: #666; font-size: 0.9em; margin-bottom: 1.5em;">
<em>Note: I wrote this post for ML researchers who meet isotherms, uptake, GCMC or classical DFT in papers on porous materials. It uses the ensembles from <a href="/blog/2026/ensembles-thermostats-barostats/">From Atoms to Temperature</a>, but can be read on its own. The motivation comes partly from <a href="/blog/2026/madfield-adsorption/">MADField</a>, a project of our group that learns from both kinds of simulation. Corrections are welcome.</em>
</p>

## Introduction

A sponge holds water because it is mostly holes. Some crystals do the same with gas. Their holes are about one nanometer wide, just large enough for a few molecules, and the walls of the holes attract the gas. When we raise the pressure of the gas outside, molecules collect inside.

{% include animation.liquid path="assets/img/blog/ads_fill.webp" still="assets/img/blog/ads_fill-still.webp" alt="Left: the open framework of the crystal MOF-5, which fills with amber methane molecules. Right: the number of methane molecules in the cell against pressure, which rises steeply at first and then bends, reaching about 116 at 100 bar." caption="Methane (amber) fills the crystal MOF-5 as the pressure outside rises from 0 to 100 bar at room temperature. The picture shows one repeating cell, 2.6 nm wide. The jagged line counts the molecules in the picture. The faint smooth line is the average over a long simulation at each pressure." %}

The crystal in the movie is MOF-5 (<span id="cite-eddaoudi2002"></span>[Eddaoudi et al., 2002](#ref-eddaoudi2002)). It is a **metal-organic framework**, or MOF: small clusters of metal atoms (purple) joined by organic rods, like joints and beams in a scaffold. By changing the joints and the beams, chemists have made a very large number of these materials (<span id="cite-furukawa2013"></span>[Furukawa et al., 2013](#ref-furukawa2013)), which are studied for storing fuel gas and capturing carbon dioxide.

Four words appear in every paper on this topic:

- **Adsorption** is the sticking of gas molecules to the walls of a solid.
- The **adsorbent** is the solid, and the **adsorbate** is the gas that sticks. Here they are MOF-5 and methane.
- **Uptake** is the amount of gas held at one temperature and one pressure.
- An **isotherm** is the curve of uptake against pressure at a fixed temperature. The smooth line in the movie is an isotherm.

How useful is the sponge? At 35 bar, one cell of MOF-5 holds about 75 methane molecules in our simulation. An empty box of the same size at the same pressure holds about 16. The crystal takes up part of the space, and yet the cell holds almost five times more gas than the empty box.

This post asks one question: **how much gas fits in the pore at a given pressure?** Two methods answer it. **Grand canonical Monte Carlo** adds and removes molecules at random and counts them. **Classical density functional theory** skips the molecules and solves for their average density. Both are also used to make training labels for machine learning, so it helps to know what each one computes and where it goes wrong.

We will use two examples. The first is a narrow tube of beads, where the exact answer is known. The second is methane in MOF-5.

## What Pressure Does

Start with the tube. Beads of diameter 1 can enter it but cannot overlap or pass each other. Its two end walls attract them. Up to nine beads could fit if they were packed perfectly.

The tube is in contact with a large supply of gas, called the **reservoir**. Beads arrive from the reservoir at any free spot, and beads inside leave. The number inside changes all the time, and settles where the two flows balance.

{% include figure.liquid loading="lazy" path="assets/img/blog/ads_balance.svg" class="img-fluid" zoomable=true alt="Left: departures rise in a straight line with the number of beads inside, while arrivals fall, with one arrival curve for low, medium and high pressure. Right: the distribution of the number of beads for the three pressures, with peaks at 0, 3 and 6." caption="Left: departures (rose) grow with the number of beads inside, because every bead can leave. Arrivals (amber) fall, because there is less room for a new bead. Higher pressure lifts the arrivals, and the crossing moves to the right. Right: the number of beads fluctuates around the crossing." %}

Read the left panel at medium pressure. With one bead inside, arrivals beat departures, so the tube fills. With five beads inside, departures win, so it empties. The curves cross near three, and the right panel shows that three is the most common count.

Pressure enters in only one place: it multiplies the arrivals. Papers express this through one of three quantities, which all describe the same knob:

- The **activity** $$z$$ is the number of beads per volume that the reservoir offers. For a dilute gas it is simply the density of the gas.
- The **chemical potential** $$\mu$$ is the same knob on a logarithmic scale: $$\mu = k_BT\ln z$$ plus a constant that depends only on temperature. It is the free energy of taking one molecule from the reservoir.
- The **fugacity** $$f$$ is the same knob in units of pressure: $$z=f/k_BT$$. For a dilute gas it equals the pressure. For methane at 100 bar, it is about 82 bar.

Together, the numbers and the positions of the molecules follow one distribution. Let $$U$$ be the total energy of $$N$$ molecules at positions $$\mathbf{r}_1,\dots,\mathbf{r}_N$$, including the attraction of the walls, and let $$\beta=1/k_BT$$.

> **Grand canonical distribution.** At fixed volume, temperature and activity,
>
> $$p(N,\mathbf{r}_1,\dots,\mathbf{r}_N) \propto \frac{z^N}{N!}\,e^{-\beta U(\mathbf{r}_1,\dots,\mathbf{r}_N)}$$
{: .block-definition }

This is the Boltzmann distribution with one addition: the number of molecules is random too, and each molecule brings a factor $$z$$. The $$N!$$ is there because the molecules are identical, so relabeling them gives the same state. (<a href="/blog/2026/ensembles-thermostats-barostats/">An earlier post</a> explains where such ensembles come from.)

For ML readers, this is an energy-based model over sets of variable size. The **uptake** is the average $$\langle N\rangle$$ under it. The two methods below are two ways to compute that average.

## One Molecule at a Time

First, a shortcut. Suppose that the gas is so thin that a molecule inside the pore never meets another. Each molecule then sees only the walls. Let $$V_{\text{wall}}(\mathbf{r})$$ be the energy of one molecule at position $$\mathbf{r}$$. The density of molecules is

$$\rho(\mathbf{r}) = z\,e^{-\beta V_{\text{wall}}(\mathbf{r})}$$

The density $$\rho(\mathbf{r})$$ is the average number of molecules per volume at $$\mathbf{r}$$. It is large where the wall attracts and zero where the wall is in the way. Its integral over the pore is the uptake:

$$\langle N\rangle = \int \rho(\mathbf{r})\,d\mathbf{r}$$

This identity holds in general, not only for a thin gas, and we will use it throughout.

The shortcut is cheap, because it needs only the energy of one molecule at each point. It is also exact when the pressure is low.

{% include figure.liquid loading="lazy" path="assets/img/blog/ads_alone.svg" class="img-fluid" zoomable=true alt="Density in the tube at low and high pressure. At low pressure the dashed no-crowding curve nearly matches the exact one, 0.8 against 0.7 beads. At high pressure it is far above the exact density, 99 against 5.7 beads." caption="The density of beads in the tube. Dashed: each bead sees only the walls. Purple: the exact answer. At low pressure they nearly agree. At high pressure the shortcut puts 99 beads in a tube that has room for nine." %}

At high pressure it fails badly, since nothing in the formula stops the beads from sitting on top of each other. The exact density also has something new: a dip next to each wall, and small ripples after it. A bead that sits at the wall keeps other beads one diameter away, and those beads arrange the next ones.

So the difficulty of adsorption is **crowding**: where one molecule goes depends on all the others. The two methods handle crowding in different ways.

## Grand Canonical Monte Carlo: Count the Molecules

The first method draws samples from the grand canonical distribution by proposing small random changes. This is **grand canonical Monte Carlo**, or GCMC (<span id="cite-adams1975"></span>[Adams, 1975](#ref-adams1975)). Each step proposes one of three moves:

1. **Move** a molecule by a small distance.
2. **Insert** a new molecule at a random position.
3. **Delete** a randomly chosen molecule.

The program then accepts or rejects the proposal. Let $$\Delta U$$ be the change of energy that the proposal would cause, $$V$$ the volume of the cell, and $$N$$ the number of molecules before the move.

> **Acceptance rule.** Accept the proposal with probability
>
> $$\begin{aligned}
> \text{move:}\quad & \min\left(1,\; e^{-\beta\Delta U}\right)\\
> \text{insert:}\quad & \min\left(1,\; \frac{zV}{N+1}\,e^{-\beta\Delta U}\right)\\
> \text{delete:}\quad & \min\left(1,\; \frac{N}{zV}\,e^{-\beta\Delta U}\right)
> \end{aligned}$$
{: .block-lemma }

The rule contains the balance from the previous figure. Pressure raises $$z$$, which helps insertions and hinders deletions. A new molecule near an attractive wall lowers the energy, so it is likely to be accepted. A new molecule on top of another one has a huge energy, so it is rejected. The appendix derives the three formulas.

{% include animation.liquid path="assets/img/blog/ads_moves.webp" still="assets/img/blog/ads_moves-still.webp" alt="Purple beads in a transparent tube. Beads are moved, inserted and deleted; accepted proposals are teal and rejected ones are rose. Below, a histogram of bead positions grows from a few bars into the exact density, with peaks at the walls." caption="Grand canonical Monte Carlo in the tube at medium pressure. Teal proposals are accepted and rose ones are rejected. Below: the average density of beads so far. After the first moves, the movie switches to a time lapse, and the bars approach the exact density (dashed)." %}

Watch the two parts of the movie together. The top shows one state at a time. The bottom counts how often each place was occupied. After two moves the histogram is a few isolated bars. After many thousands of moves it is the density $$\rho(\mathbf{r})$$, and its area is the uptake.

**Rejected moves count too.** When a proposal is rejected, the old state is recorded once more. This looks like a waste, but it is how the chain gives more weight to states that are hard to leave. Averaging over accepted moves only would give a wrong answer.

GCMC does not approximate anything about crowding. Given the energy function and enough moves, it converges to the right average. In the tube it gives 3.240 beads, and the exact answer is 3.242.

## Classical DFT: Solve for the Density

GCMC builds the density from many samples. Can we find the density directly?

That is the idea of **classical density functional theory**, or classical DFT (<span id="cite-evans1979"></span>[Evans, 1979](#ref-evans1979)). The name is shared with the DFT of quantum chemistry, and so is the principle: work with a density instead of all the particles. But the density here is of molecules, not of electrons. No quantum mechanics is involved.

Go back to the shortcut, and add one term for crowding:

$$\rho(\mathbf{r}) = z\,\exp\Big[-\beta V_{\text{wall}}(\mathbf{r}) - c(\mathbf{r};\rho)\Big]$$

The new term $$c(\mathbf{r};\rho)$$ is the cost, in units of $$k_BT$$, of placing one more molecule at $$\mathbf{r}$$ among the molecules that are already there. Where the surroundings are full, the cost is high and the density goes down. Where neighbors attract, the cost can be negative.

The cost depends on the density, and the density depends on the cost. So we solve in a loop:

1. Guess a density. The shortcut above is a natural start.
2. Compute the crowding cost at every point.
3. Update the density with the formula, taking only a small step.
4. Repeat until the density stops changing.

{% include animation.liquid path="assets/img/blog/ads_relax.webp" still="assets/img/blog/ads_relax-still.webp" alt="Left: a teal density curve in the tube moves step by step onto the purple Monte Carlo histogram. Right: the number of beads inside, which starts far too high, drops, and settles on the Monte Carlo value of 4.9 after 74 steps." caption="Classical DFT in the tube. The teal curve starts from the shortcut without crowding, which is far off the chart, and is then corrected step by step. After 74 steps it lies on the Monte Carlo average (purple), including the dips and the ripples. Right: the number of beads inside, which is the area under the teal curve." %}

There are no beads in this computation and no random numbers. The curve that moves is the average itself. After 74 steps it gives 4.888 beads, and a long Monte Carlo run gives 4.886.

### Where the cost comes from

The loop looks like a recipe, but it minimizes one number.

> **Classical DFT.** There is a functional $$\Omega[\rho]$$, called the grand potential, whose minimum over all densities is reached at the equilibrium density:
>
> $$\begin{aligned}
> \beta\,\Omega[\rho] = {}& \int \rho(\mathbf{r})\left[\ln\frac{\rho(\mathbf{r})}{z} - 1 + \beta V_{\text{wall}}(\mathbf{r})\right]d\mathbf{r}\\
> &+ F_{\text{crowd}}[\rho]
> \end{aligned}$$
>
> The crowding cost is $$c(\mathbf{r};\rho)=\delta F_{\text{crowd}}/\delta\rho(\mathbf{r})$$.
{: .block-definition }

Setting the derivative of $$\Omega$$ to zero gives the formula in the loop. If you know variational inference, this is familiar. We minimize an objective over densities, and at the minimum its value is $$-\ln$$ of the normalizing constant of the grand canonical distribution.

The integral is known exactly. Everything difficult sits in $$F_{\text{crowd}}$$, which papers call the **excess free energy functional**. The theory says that it exists, and that it does not depend on the walls. It does not tell us what it is. For beads on a line, <span id="cite-percus1976"></span>[Percus (1976)](#ref-percus1976) found the exact form, and this is why the teal curve above lands on the Monte Carlo result.

**For real molecules in three dimensions, nobody knows the exact functional, and every program uses an approximation.** This is the one sentence to remember about labels from classical DFT. A better solver does not remove the error, because the error is in the functional.

### Two routes to one density

The tube made both methods easy to draw. In a real material they look like this, for carbon dioxide in a crystal with long hexagonal channels:

{% include figure.liquid loading="lazy" path="assets/img/blog/adsorption_gcmc_cdft_particle_density.png" class="img-fluid" zoomable=true alt="Panel a: Monte Carlo deletes, inserts, moves and rotates carbon dioxide molecules in a crystal with hexagonal channels, and averages the number of molecules over many snapshots. Panel b: classical DFT turns a faint initial density into a converged density along the channel walls, whose integral is the uptake. Panel c: the Monte Carlo snapshots are averaged into a density that also follows the channel walls." caption="Two routes to the density of gas in a crystal. (a) Monte Carlo collects snapshots of molecules, and the average count is the uptake. (b) Classical DFT starts from a guess and iterates to the converged density, and its integral is the uptake. (c) Averaging the Monte Carlo snapshots on a grid gives a density too, so the two methods can be compared point by point. Adapted from our MADField project." %}

Each panel has a partner in the tube. Panel (a) is the row of beads that changes move by move. Carbon dioxide is a rod and not a ball, so the moves also rotate it. Panel (b) is the teal curve that settles step by step. Panel (c) is the histogram that grows under the beads.

The uptake can be read from either route, by counting molecules or by integrating the density. **The density is the common language of the two methods.** We will use it to compare them, and later to train a model on both.

## Where Each One Struggles

Now take both methods to methane in MOF-5. I wrote a small program for each. They use the same crystal, the same energies and the same room temperature. The functional is a textbook one: hard spheres, plus an average attraction between the molecules.

{% include figure.liquid loading="lazy" path="assets/img/blog/ads_isotherm.svg" class="img-fluid" zoomable=true alt="Left: methane isotherms in MOF-5. Without crowding the uptake rises almost in a straight line; classical DFT bends and reaches 131 molecules at 100 bar; Monte Carlo reaches 116. Right: the fraction of accepted insertions falls from 33 percent in an empty cell to 5 percent at 116 molecules." caption="Methane in MOF-5 at 298 K. Left: the isotherm from the shortcut without crowding, from classical DFT with a simple functional, and from Monte Carlo. Right: the fraction of insertions that Monte Carlo accepts, which falls as the cell fills." %}

All three agree at 1 bar, where the molecules rarely meet. After that they separate. The shortcut keeps climbing almost in a straight line, because its molecules never get in each other's way.

**Monte Carlo becomes slow.** In an empty cell, one insertion in three is accepted. At 100 bar it is one in twenty, because most random positions are already taken. The answer is still right, but each useful sample costs more. For larger molecules or tighter pores, almost every insertion fails, and special moves are needed. The statistical error here is below 0.2 molecules at every pressure, because methane is small and the pores of MOF-5 are wide.

**Classical DFT is biased.** It finds 29% too many molecules at 35 bar and 13% too many at 100 bar. The reason is in my simple functional. It lets each molecule feel the *average* attraction of the density around it. In a small pocket that holds one molecule at most, that average includes the molecule itself, so the molecule attracts itself. The cost comes out too low, and the pocket fills too early.

Better functionals reduce this error. A common one is based on **PC-SAFT**, an equation of state for real fluids (<span id="cite-gross2001"></span>[Gross and Sadowski, 2001](#ref-gross2001); <span id="cite-sauer2017"></span>[Sauer and Gross, 2017](#ref-sauer2017)), and it has been tested against GCMC on porous materials (<span id="cite-dufour2025"></span>[Dufour-Decieux et al., 2025](#ref-dufour2025)). So the size of the error in my figure belongs to my functional, not to classical DFT in general. That some error remains does belong to it.

Now look at *where* the molecules are.

{% include figure.liquid loading="lazy" path="assets/img/blog/ads_slices.svg" class="img-fluid" zoomable=true alt="Six maps of methane density in MOF-5, at 1 bar and 65 bar, from the shortcut, classical DFT and Monte Carlo. At 1 bar all three look alike. At 65 bar the shortcut is much too dark, while classical DFT and Monte Carlo show the same pattern with 120 and 101 molecules." caption="The density of methane in one cell of MOF-5, averaged through the cell from front to back. Dark means many molecules. The white holes are the metal clusters, where no methane fits. The number in each map is the uptake. Top: 1 bar. Bottom: 65 bar." %}

At 1 bar the methane sits in dark spots around the metal clusters, and all three maps look the same. At 65 bar the shortcut keeps piling molecules into those spots. Classical DFT and Monte Carlo instead fill the spots and move on to the rest of the pore.

Compare the last two maps at 65 bar. They show nearly the same pattern, and the correlation between the two densities is 0.995. The totals are 120 and 101. **In this example, classical DFT gets the picture right and the total wrong.** Keep this in mind for the last section.

## What the Experiment Reports

One more detail matters before comparing a simulation with a measurement. The simulation counts every molecule in the cell. This is the **absolute uptake**. An experiment usually cannot do that. It measures how much *more* gas the sample holds than the same open space would hold without any attraction. This is the **excess uptake** (<span id="cite-myers2002"></span>[Myers and Monson, 2002](#ref-myers2002)):

$$N_{\text{excess}} = \langle N\rangle - \rho_{\text{gas}}\,V_{\text{open}}$$

Here $$\rho_{\text{gas}}$$ is the density of the gas outside, and $$V_{\text{open}}$$ is the open volume of the cell. For MOF-5 it is 81% of the cell in our model.

{% include figure.liquid loading="lazy" path="assets/img/blog/ads_excess.svg" class="img-fluid" zoomable=true alt="Absolute and excess uptake of methane in MOF-5 against pressure. The absolute uptake keeps rising to 116 molecules at 100 bar. The excess uptake flattens at about 77 near 80 bar and then falls slightly." caption="Absolute uptake (purple) and excess uptake (rose) for methane in MOF-5, from the same Monte Carlo runs. The shaded gap is the gas that would fill the open space anyway." %}

The two curves start together and then separate. The absolute uptake keeps rising. The excess uptake is flat near 80 bar and then falls. The pore is not losing gas there. The gas outside is getting denser faster than the gas inside.

A model trained on one of these numbers should not be scored on the other. At 100 bar they differ by 41 molecules out of 116.

A second derived number is the **working capacity**: the uptake when the tank is full minus the uptake when it counts as empty. For methane the usual pressures are 65 and 5.8 bar. For MOF-5 our isotherm gives about 85 molecules per cell, or roughly 184 cm³ of gas (at standard conditions) per cm³ of crystal.

## What Should a Model Predict?

A program that screens materials needs the uptake of a very large number of crystals, so there is a clear use for a model that predicts it quickly. The obvious design is a regression from crystal to uptake. The two tubes below show what that design cannot see.

{% include figure.liquid loading="lazy" path="assets/img/blog/ads_twins.svg" class="img-fluid" zoomable=true alt="Two tubes at the same pressure hold 2.1 beads each. In the first the beads gather at the walls, in the second they gather in the middle. Their isotherms lie almost on top of each other." caption="Two tubes with different walls. Left: in tube 1 the beads gather at the ends, and in tube 2 they gather in the middle. Right: their isotherms are almost the same at every pressure." %}

The first tube attracts beads to its ends, and the second attracts them to its middle. Their isotherms never differ by more than 0.09 beads. Someone who sees only the uptake cannot tell them apart, although the beads are in different places.

The alternative is to predict the density $$\rho(\mathbf{r})$$ and integrate it. This has three attractions:

- **It is a richer label.** One simulation gives one uptake, but a value of the density at every point of the cell.
- **It is mostly local.** The density at a point depends mainly on the nearby atoms and the nearby gas. The uptake depends on the whole cell.
- **It can be inspected.** The map shows which part of the pore holds the gas.

There is one difference from the densities that most generative models learn. A probability density integrates to one. This one integrates to $$\langle N\rangle$$, which is the very number we want. The model must therefore learn the total as well as the shape, and it must not normalize the total away.

Which labels should it learn from? The two methods complement each other. Monte Carlo labels are trusted but expensive, and their noise shrinks if we pay for more moves. Classical DFT labels are cheaper but slightly wrong, and more computing does not fix them.

The maps above suggest how to combine them. If the cheap method gets the pattern right and the total wrong, a model can learn the pattern from many cheap labels, and learn the correction from a few expensive ones. This is what our group did in [MADField](/blog/2026/madfield-adsorption/) ([Kim et al., 2026](https://arxiv.org/abs/2606.21284)): it learns density fields from a large set of classical DFT results and a smaller set of GCMC results, and integrates them to rank materials for methane storage.

Both kinds of label share a limit. They answer the question for the energy function that we chose, usually in a crystal that is perfect and rigid. A model that matches GCMC perfectly inherits all of these assumptions.

## Summary

- Pressure sets how fast molecules arrive in the pore. The uptake is the average count at which arrivals and departures balance.
- When the gas is thin, each molecule sees only the walls, and one simple formula gives the density. Crowding is what makes the problem hard.
- GCMC inserts, deletes and moves molecules. It is correct for the chosen energies, but insertions fail more often as the pore fills.
- Classical DFT solves for the average density in a loop. It has no sampling noise, but its functional is approximate, and more computing does not remove that bias.
- Uptake is the integral of the density. Two materials can share an isotherm and hold the gas in different places.
- A simulation counts all the gas in the pore. An experiment usually reports only the excess over the same open space without attraction, so the two numbers differ.

## Appendix

### Deriving the acceptance rule

Write a state as an ordered list of $$N$$ positions in the volume $$V$$. Its probability is $$\pi_N \propto \frac{z^N}{N!}e^{-\beta U_N}$$. The chain keeps this distribution if the flow between every pair of states is equal in both directions (detailed balance).

- An insertion picks a position uniformly, with probability density $$1/V$$, and puts the new molecule at a random place in the list, with probability $$1/(N+1)$$.
- The reverse deletion picks that molecule among $$N+1$$, with probability $$1/(N+1)$$.

If insertions and deletions are attempted equally often, the Metropolis ratio for the insertion is

$$\frac{\pi_{N+1}\cdot\frac{1}{N+1}}{\pi_N\cdot\frac{1}{V}\cdot\frac{1}{N+1}} = \frac{z^{N+1}/(N+1)!}{z^N/N!}\,V\,e^{-\beta\Delta U} = \frac{zV}{N+1}\,e^{-\beta\Delta U}$$

The deletion from $$N$$ molecules is the inverse of the insertion from $$N-1$$, which gives $$\frac{N}{zV}e^{-\beta\Delta U}$$. In terms of the chemical potential, $$z=e^{\beta\mu}/\Lambda^3$$, where $$\Lambda$$ is the thermal wavelength of the molecule.

### The arrival curve

In the balance figure, the departure rate with $$N$$ beads is $$N$$ (each bead leaves at rate 1). The arrival rate is

$$a_N = z\int \left\langle e^{-\beta\Delta U(\mathbf{r})}\right\rangle_N d\mathbf{r}$$

where the average runs over states with $$N$$ beads, and $$\Delta U(\mathbf{r})$$ is the energy of adding a bead at $$\mathbf{r}$$. For hard beads the integral is the average free space, weighted by the attraction of the walls. Balance between neighboring counts gives $$p(N+1)/p(N) = a_N/(N+1)$$, which is how the right panel follows from the left.

### The tube

The bead centers move in $$[0,8]$$ with wall energy $$-2.5\,(e^{-x/0.6}+e^{-(8-x)/0.6})\,k_BT$$. If the reservoir is a line of the same beads with density $$b$$, its activity is $$z=\frac{b}{1-b}e^{b/(1-b)}$$. Low, medium and high pressure mean $$b=0.05$$, $$0.3$$ and $$0.6$$, and the DFT movie uses $$0.5$$. Percus' functional in units of $$k_BT$$ is

$$F_{\text{crowd}}[\rho] = -\int \rho(x)\,\ln\left(1-\int_{x-1}^{x}\rho(y)\,dy\right)dx$$

The inner integral is the chance that the space just before $$x$$ is taken. It shows why the functional must look at a neighborhood: a version that uses only the density at the point $$x$$ gives 4.32 beads instead of 4.89 for the movie.

| Pressure | Exact | Classical DFT | Monte Carlo | No crowding | Insertions accepted |
|---|---:|---:|---:|---:|---:|
| Low | 0.683 | 0.683 | 0.682 | 0.82 | 41% |
| Medium | 3.242 | 3.242 | 3.240 | 9.67 | 38% |
| High | 5.675 | 5.673 | 5.671 | 98.8 | 7% |

### Methane in MOF-5

- **Crystal.** The cubic cell of <a href="#ref-eddaoudi2002">Eddaoudi et al.</a>, 25.832 Å wide, with 424 atoms that do not move.
- **Energies.** Lennard-Jones parameters for the framework from <span id="cite-dubbeldam2007"></span>[Dubbeldam et al. (2007)](#ref-dubbeldam2007). Methane is one bead (158.5 K, 3.72 Å). Pairs use Lorentz-Berthelot mixing, cut at 12 Å and shifted.
- **Reservoir.** Pressure is converted to fugacity and gas density with the Peng-Robinson equation (<span id="cite-peng1976"></span>[Peng and Robinson, 1976](#ref-peng1976)).
- **Monte Carlo.** 12 million moves per pressure, of which the first fifth is discarded. Densities are averaged over the symmetries of the crystal.
- **Functional.** White Bear hard-sphere theory (<span id="cite-roth2002"></span>[Roth et al., 2002](#ref-roth2002); <span id="cite-roth2010"></span>[Roth, 2010](#ref-roth2010)) in an antisymmetrized form that stays stable in tight spots (<span id="cite-rosenfeld1997"></span>[Rosenfeld et al., 1997](#ref-rosenfeld1997)), plus the average Lennard-Jones attraction, on a grid of 96³ points.
- **Checks.** The helium void fraction is 0.8038, against 0.8035 in an example of the RASPA package (<span id="cite-dubbeldam2016"></span>[Dubbeldam et al., 2016](#ref-dubbeldam2016); <span id="cite-ran2024"></span>[Ran et al., 2024](#ref-ran2024)) with the same parameters. Pure methane at 35 and 100 bar comes out 4% and 10% less dense than the Peng-Robinson equation gives, mostly because the attraction is cut and shifted. These programs are for illustration. For research, use an established package.
- **Units.** One molecule per cell of MOF-5 equals 2.16 cm³ of gas at standard conditions per cm³ of crystal.

The numbers behind the isotherm figure, in molecules per cell:

| Pressure | No crowding | Classical DFT | Monte Carlo | Insertions accepted |
|---:|---:|---:|---:|---:|
| 1 bar | 2.7 | 2.8 | 2.7 | 33% |
| 10 bar | 26.7 | 32.6 | 26.6 | 28% |
| 35 bar | 88.6 | 96.5 | 74.6 | 13% |
| 65 bar | 155 | 120 | 101 | 7% |
| 100 bar | 224 | 131 | 116 | 5% |

### PC-SAFT in one paragraph

SAFT stands for statistical associating fluid theory. PC-SAFT describes a molecule as a chain of $$m$$ round segments with diameter $$\sigma$$ and attraction strength $$\varepsilon$$, which interact through a modified square-well potential. The three numbers are fitted to the measured properties of the pure fluid. To use it in classical DFT, the hard-sphere part is replaced by a theory like the one above, and the attraction is evaluated with a density averaged over a small neighborhood. Unlike the average attraction in my functional, it is tuned to reproduce the real fluid in bulk.

## References

- <span id="ref-eddaoudi2002"></span>Eddaoudi, M. et al. (2002). Systematic design of pore size and functionality in isoreticular MOFs and their application in methane storage. [Science 295, 469](https://doi.org/10.1126/science.1067208). <a href="#cite-eddaoudi2002" class="reversefootnote" role="doc-backlink">↩</a>
- <span id="ref-furukawa2013"></span>Furukawa, H., Cordova, K. E., O'Keeffe, M. & Yaghi, O. M. (2013). The chemistry and applications of metal-organic frameworks. [Science 341, 1230444](https://doi.org/10.1126/science.1230444). <a href="#cite-furukawa2013" class="reversefootnote" role="doc-backlink">↩</a>
- <span id="ref-adams1975"></span>Adams, D. J. (1975). Grand canonical ensemble Monte Carlo for a Lennard-Jones fluid. *Molecular Physics, 29*(1), 307-311. [DOI](https://doi.org/10.1080/00268977500100211). <a href="#cite-adams1975" class="reversefootnote" role="doc-backlink">↩</a>
- <span id="ref-evans1979"></span>Evans, R. (1979). The nature of the liquid-vapour interface and other topics in the statistical mechanics of non-uniform, classical fluids. *Advances in Physics, 28*(2), 143-200. [DOI](https://doi.org/10.1080/00018737900101365). <a href="#cite-evans1979" class="reversefootnote" role="doc-backlink">↩</a>
- <span id="ref-percus1976"></span>Percus, J. K. (1976). Equilibrium state of a classical fluid of hard rods in an external field. [J. Stat. Phys. 15, 505](https://doi.org/10.1007/BF01020803). <a href="#cite-percus1976" class="reversefootnote" role="doc-backlink">↩</a>
- <span id="ref-gross2001"></span>Gross, J. & Sadowski, G. (2001). Perturbed-chain SAFT: An equation of state based on a perturbation theory for chain molecules. *Industrial & Engineering Chemistry Research, 40*(4), 1244-1260. [DOI](https://doi.org/10.1021/ie0003887). <a href="#cite-gross2001" class="reversefootnote" role="doc-backlink">↩</a>
- <span id="ref-sauer2017"></span>Sauer, E. & Gross, J. (2017). Classical density functional theory for liquid-fluid interfaces and confined systems. *Industrial & Engineering Chemistry Research, 56*(14), 4119-4135. [DOI](https://doi.org/10.1021/acs.iecr.6b04551). <a href="#cite-sauer2017" class="reversefootnote" role="doc-backlink">↩</a>
- <span id="ref-dufour2025"></span>Dufour-Decieux, V., Rehner, P., Schilling, J., Moubarak, E., Gross, J. & Bardow, A. (2025). Classical density functional theory as a fast and accurate method for adsorption property prediction of porous materials. *AIChE Journal, 71*(6), e18779. [DOI](https://doi.org/10.1002/aic.18779). <a href="#cite-dufour2025" class="reversefootnote" role="doc-backlink">↩</a>
- <span id="ref-myers2002"></span>Myers, A. L. & Monson, P. A. (2002). Adsorption in porous materials at high pressure: Theory and experiment. [Langmuir 18, 10261](https://doi.org/10.1021/la026399h). <a href="#cite-myers2002" class="reversefootnote" role="doc-backlink">↩</a>
- <span id="ref-dubbeldam2007"></span>Dubbeldam, D., Walton, K. S., Ellis, D. E. & Snurr, R. Q. (2007). Exceptional negative thermal expansion in isoreticular metal-organic frameworks. [Angew. Chem. Int. Ed. 46, 4496](https://doi.org/10.1002/anie.200700218). <a href="#cite-dubbeldam2007" class="reversefootnote" role="doc-backlink">↩</a>
- <span id="ref-peng1976"></span>Peng, D.-Y. & Robinson, D. B. (1976). A new two-constant equation of state. [Ind. Eng. Chem. Fundam. 15, 59](https://doi.org/10.1021/i160057a011). <a href="#cite-peng1976" class="reversefootnote" role="doc-backlink">↩</a>
- <span id="ref-roth2002"></span>Roth, R., Evans, R., Lang, A. & Kahl, G. (2002). Fundamental measure theory for hard-sphere mixtures revisited: the White Bear version. [J. Phys. Condens. Matter 14, 12063](https://doi.org/10.1088/0953-8984/14/46/313). <a href="#cite-roth2002" class="reversefootnote" role="doc-backlink">↩</a>
- <span id="ref-roth2010"></span>Roth, R. (2010). Fundamental measure theory for hard-sphere mixtures: a review. *Journal of Physics: Condensed Matter, 22*(6), 063102. [DOI](https://doi.org/10.1088/0953-8984/22/6/063102). <a href="#cite-roth2010" class="reversefootnote" role="doc-backlink">↩</a>
- <span id="ref-rosenfeld1997"></span>Rosenfeld, Y., Schmidt, M., Löwen, H. & Tarazona, P. (1997). Fundamental-measure free-energy density functional for hard spheres: Dimensional crossover and freezing. [Phys. Rev. E 55, 4245](https://doi.org/10.1103/PhysRevE.55.4245). <a href="#cite-rosenfeld1997" class="reversefootnote" role="doc-backlink">↩</a>
- <span id="ref-dubbeldam2016"></span>Dubbeldam, D., Calero, S., Ellis, D. E. & Snurr, R. Q. (2016). RASPA: molecular simulation software for adsorption and diffusion in flexible nanoporous materials. *Molecular Simulation, 42*(2), 81-101. [DOI](https://doi.org/10.1080/08927022.2015.1010082). <a href="#cite-dubbeldam2016" class="reversefootnote" role="doc-backlink">↩</a>
- <span id="ref-ran2024"></span>Ran, Y. A., et al. (2024). RASPA3: A Monte Carlo code for computing adsorption and diffusion in nanoporous materials and thermodynamics properties of fluids. *The Journal of Chemical Physics, 161*(11), 114106. [DOI](https://doi.org/10.1063/5.0226249). <a href="#cite-ran2024" class="reversefootnote" role="doc-backlink">↩</a>
