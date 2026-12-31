---
layout: post
title: "Filling a Pore: Gas Adsorption for ML Researchers"
date: 2026-05-21
last_updated: 2026-12-31
description: "How much gas fits in a pore? Isotherms, grand canonical Monte Carlo, classical DFT, and what a machine learning model should predict."
post_type: tutorial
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

Suppose that we are given a porous material, a gas species, a temperature, and a pressure. How much gas can we store in the material? For example, the following animation shows how the number of methane molecules inside a porous crystal changes as we increase the pressure. The pores are approximately a nanometer in size, and the gas molecules are attracted to the surfaces of the pores.

{% include animation.liquid path="assets/img/blog/ads_fill.webp" still="assets/img/blog/ads_fill-still.webp" alt="Left: the open framework of the crystal MOF-5, which fills with amber methane molecules. Right: the number of methane molecules in the cell against pressure, which rises steeply at first and then bends, reaching about 116 at 100 bar." caption="Methane (amber) fills the crystal MOF-5 as the pressure outside rises from 0 to 100 bar at room temperature. The picture shows one repeating cell, 2.6 nm wide. The jagged line counts the molecules in the picture. The faint smooth line is the average over a long simulation at each pressure." %}

The crystal in this example is MOF-5 (<span id="cite-eddaoudi2002"></span>[Eddaoudi et al., 2002](#ref-eddaoudi2002)), a **metal-organic framework** (MOF) consisting of metal clusters (purple) connected by organic linkers. By varying the metal clusters and the linkers, we can construct a large number of different MOFs (<span id="cite-furukawa2013"></span>[Furukawa et al., 2013](#ref-furukawa2013)). One of the main applications of these materials is gas storage and separation, e.g., methane storage and carbon dioxide capture.

To discuss how to predict this number, let me first introduce some terminology commonly used in the literature.

The accumulation of gas molecules on a surface is called **adsorption**. We refer to the solid as the **adsorbent** and the gas being adsorbed as the **adsorbate**. In the above example, MOF-5 and methane correspond to the adsorbent and the adsorbate, respectively.

The amount of gas adsorbed at a given temperature and pressure is called the **uptake**. By varying the pressure while fixing the temperature, we obtain a curve called an **isotherm**, shown on the right in the animation.

How much do we gain by introducing the adsorbent? In our simulation, a unit cell of MOF-5 contains approximately 75 methane molecules at 35 bar. An empty box of the same volume at the same temperature and pressure contains only about 16 molecules. Interestingly, even though the framework occupies part of the volume available to the gas, we can store almost five times as many molecules.

From an ML perspective, predicting the uptake seems to be a scalar regression problem. However, the uptake is the integral of a more informative quantity, the equilibrium density field $$\rho(\mathbf{r})$$, which gives the average number of molecules per unit volume at position $$\mathbf{r}$$. In particular, knowing the density also tells us where the molecules tend to be adsorbed.

In this post, I will introduce two widely used approaches for computing this density. **Grand canonical Monte Carlo** (GCMC) estimates the density by sampling molecular configurations, whereas **classical density functional theory** (cDFT) directly optimizes over density functions. Both approaches are used to generate training data for ML models, and it is useful to understand the assumptions made in generating these labels.

We will first consider a one-dimensional example, a narrow tube in which the molecules line up in a single row. We can compute the exact solution for this example and use it to check both methods. We will then apply them to the methane adsorption problem introduced above.

## How Does Pressure Affect Adsorption?

In MOF-5, the uptake increased with the pressure outside the crystal. How does the pressure outside determine the number of molecules inside? This is easier to see in the one-dimensional example. Consider a tube with a length of nine, holding a single row of beads of diameter 1. The beads cannot overlap, so at most nine of them fit. The two end walls attract the beads, as the surface of a pore attracts methane.

The tube is in contact with a large supply of gas, called the **reservoir**. Beads arrive from the reservoir at any free spot, and beads inside leave. We do not ask how a bead reaches a spot in the middle, since the equilibrium does not depend on the route. The number of beads inside is therefore not something we choose. We fix the volume, the temperature, and the pressure of the reservoir, and the number is the outcome. It changes all the time, and settles where the two flows balance.

{% include figure.liquid loading="lazy" path="assets/img/blog/ads_balance.svg" class="img-fluid" zoomable=true alt="Left: departures rise in a straight line with the number of beads inside, while arrivals fall, with one arrival curve for low, medium and high pressure. Right: the distribution of the number of beads for the three pressures, with peaks at 0, 3 and 6." caption="Left: departures (rose) grow with the number of beads inside, because every bead can leave. Arrivals (amber) fall, because there is less room for a new bead. Higher pressure lifts the arrivals, and the crossing moves to the right. Right: the number of beads fluctuates around the crossing." %}

For example, consider the intermediate pressure in the left panel. When there is only one bead in the tube, the arrival rate is higher than the departure rate. With five beads, the opposite holds. The two rates become approximately equal at three beads, which is also the mode of the distribution in the right panel.

In this description, pressure enters in only one place: it multiplies the arrivals. What matters for the equilibrium is the ratio between the arrival and departure rates. When we introduce Monte Carlo below, we will use different rates with the same ratio.

For a dilute gas, the arrival rate is proportional to the pressure. At high pressure, the molecules in the reservoir also interact with each other, so doubling the pressure does not exactly double the arrivals. Instead of the pressure, papers therefore use one of the following three quantities, which all describe the same knob:

- The **activity** $$z$$ is the number of beads per volume that the reservoir offers. For a dilute gas it is simply the density of the gas.
- The **chemical potential** $$\mu$$ is the same knob on a logarithmic scale: $$\mu = k_BT\ln z$$ plus a constant that depends only on temperature. It is the change in the free energy of the reservoir when we add one molecule to it.
- The **fugacity** $$f$$ is the same knob in units of pressure: $$z=f/k_BT$$. For a dilute gas it equals the pressure. For methane at 100 bar, it is about 82 bar.

So far, we have only considered the number of beads. We would also like to know where they are, so we need a joint distribution over the number of molecules and their positions. Let $$U$$ be the total energy of $$N$$ molecules at positions $$\mathbf{r}_1,\dots,\mathbf{r}_N$$, including the attraction of the walls, and let $$\beta=1/k_BT$$.

> **Grand canonical distribution.** At fixed volume, temperature and activity,
>
> $$p(N,\mathbf{r}_1,\dots,\mathbf{r}_N) \propto \frac{z^N}{N!}\,e^{-\beta U(\mathbf{r}_1,\dots,\mathbf{r}_N)}$$
{: .block-definition }

This is the Boltzmann distribution with one addition: the number of molecules is random too, and each molecule brings a factor $$z$$. The $$N!$$ is there because the molecules are identical, so relabeling them gives the same state. (<a href="/blog/2026/ensembles-thermostats-barostats/">An earlier post</a> explains where such ensembles come from.)

For ML readers, this is an energy-based model over sets of variable size. The **uptake** is the average $$\langle N\rangle$$ under it. The two methods below are two ways to compute that average. For the tube, we can also compute it exactly. Since the beads keep their order, we can integrate over their positions one bead at a time.

## Adsorption in the Low-Pressure Limit

Let us first consider the low-pressure limit, where we can neglect the interaction between gas molecules. In this case, each molecule only interacts with the adsorbent. Let us denote the potential energy of a single molecule at position $$\mathbf{r}$$ by $$V_{\text{wall}}(\mathbf{r})$$. The total energy is then a sum over the molecules, and the grand canonical distribution becomes a product.

$$p(N,\mathbf{r}_1,\dots,\mathbf{r}_N) \propto \frac{1}{N!}\prod_{i=1}^N z\,e^{-\beta V_{\text{wall}}(\mathbf{r}_i)}$$

What is the average number of molecules at each position? Let $$Q = \int z\,e^{-\beta V_{\text{wall}}(\mathbf{r})}\,d\mathbf{r}$$. Integrating over the positions gives $$p(N) \propto Q^N/N!$$, which is a Poisson distribution with mean $$Q$$. Given the number of molecules, each of them is located at $$\mathbf{r}$$ with probability density $$z\,e^{-\beta V_{\text{wall}}(\mathbf{r})}/Q$$. Multiplying the average number by this probability density, $$Q$$ cancels and we obtain the density.

$$\rho(\mathbf{r}) = z\,e^{-\beta V_{\text{wall}}(\mathbf{r})}$$

This looks like a Boltzmann distribution without its normalizing constant. The constant is missing because $$\rho$$ also determines how many molecules there are, so it should not integrate to one. The density is large where the wall attracts and zero where the wall is in the way. Its integral over the pore is the uptake:

$$\langle N\rangle = \int \rho(\mathbf{r})\,d\mathbf{r}$$

This identity holds in general, not only for a thin gas, and we will use it throughout.

In the low-pressure limit, computing the density simply amounts to evaluating the potential energy of a single molecule at each position. We will refer to this approximation as the shortcut in the figures below. How accurate is this approximation as we increase the pressure?

{% include figure.liquid loading="lazy" path="assets/img/blog/ads_alone.svg" class="img-fluid" zoomable=true alt="Density in the tube at low and high pressure. At low pressure the dashed no-crowding curve nearly matches the exact one, 0.8 against 0.7 beads. At high pressure it is far above the exact density, 99 against 5.7 beads." caption="The density of beads in the tube. Dashed: each bead sees only the walls. Purple: the exact answer. At low pressure they nearly agree. At high pressure the shortcut puts 99 beads in a tube that has room for nine." %}

At high pressure, the above approximation assigns a nonzero probability to configurations in which multiple beads overlap. In the exact solution, we observe a decrease in density next to the peak at each wall, followed by smaller oscillations. This is because a bead located near a wall excludes other beads within one diameter, which in turn affects the distribution of the remaining beads.

Hence, the main difficulty is to account for the interaction among the adsorbate molecules, in particular the **crowding** due to their finite size. Let us see how GCMC and classical DFT address this issue.

## Grand Canonical Monte Carlo: Count the Molecules

We know the grand canonical distribution up to a constant, so we can estimate any average under it using Markov chain Monte Carlo. The first method draws samples by proposing small random changes. Since the number of molecules is also random, the changes include adding and removing molecules. This is **grand canonical Monte Carlo**, or GCMC (<span id="cite-adams1975"></span>[Adams, 1975](#ref-adams1975)). Each step proposes one of three moves:

1. **Move** a molecule by a small distance.
2. **Insert** a new molecule at a random position.
3. **Delete** a randomly chosen molecule.

If we accepted every proposal, the molecules would soon overlap. To sample from the correct distribution, we accept or reject each proposal depending on how it changes the probability of the state. Let $$\Delta U$$ be the change of energy that the proposal would cause, $$V$$ the volume of the cell, and $$N$$ the number of molecules before the move.

> **Acceptance rule.** Accept the proposal with probability
>
> $$\begin{aligned}
> \text{move:}\quad & \min\left(1,\; e^{-\beta\Delta U}\right)\\
> \text{insert:}\quad & \min\left(1,\; \frac{zV}{N+1}\,e^{-\beta\Delta U}\right)\\
> \text{delete:}\quad & \min\left(1,\; \frac{N}{zV}\,e^{-\beta\Delta U}\right)
> \end{aligned}$$
{: .block-lemma }

The rule contains the balance between arrivals and departures. A higher pressure raises $$z$$, which helps insertions and hinders deletions. In the tube, we put the whole effect into the arrivals, but the ratio of the two rates, and hence the equilibrium, is the same. A new molecule near an attractive wall lowers the energy, so it is likely to be accepted. A new molecule on top of another one has a huge energy, so it is rejected. The appendix derives the three formulas.

{% include animation.liquid path="assets/img/blog/ads_moves.webp" still="assets/img/blog/ads_moves-still.webp" alt="Purple beads in a transparent tube. Beads are moved, inserted and deleted; accepted proposals are teal and rejected ones are rose. Below, a histogram of bead positions grows from a few bars into the exact density, with peaks at the walls." caption="Grand canonical Monte Carlo in the tube at medium pressure. Teal proposals are accepted and rose ones are rejected. Below: the average density of beads so far. After the first moves, the movie switches to a time lapse, and the bars approach the exact density (dashed)." %}

Watch the two parts of the movie together. The top shows one state at a time. The bottom counts how often each place was occupied. After two moves the histogram is a few isolated bars. After many thousands of moves it is the density $$\rho(\mathbf{r})$$, and its area is the uptake.

Note that if we reject a proposal, we need to include the current configuration once more when computing the average. Otherwise, we would underestimate the probability of configurations with a high rejection rate.

Given the potential energy function and assuming that the Markov chain is ergodic, GCMC gives an asymptotically exact estimate even in the presence of strong interactions. For example, the estimated number of beads in the tube is 3.240, compared to the exact value of 3.242.

## Classical DFT: Solve for the Density

So far, we have estimated the equilibrium density by first sampling the positions of all the molecules and then averaging over the samples. Can we directly compute the equilibrium density without sampling the molecular configurations?

This is the idea behind **classical density functional theory** (<span id="cite-evans1979"></span>[Evans, 1979](#ref-evans1979)). If you have read my previous post on DFT in quantum chemistry, the formulation will look quite familiar. The main difference is that we are interested in the density of classical gas molecules, whereas in quantum chemistry we were interested in the electron density.

To solve for the density, we need a property that singles it out among all possible densities. Equilibrium provides one: the equilibrium density minimizes a free energy, just as the ground-state electron density minimizes the energy.

> **Classical DFT.** There is a functional $$\Omega[\rho]$$, called the grand potential, whose minimum over all densities is reached at the equilibrium density:
>
> $$\begin{aligned}
> \beta\,\Omega[\rho] = {}& \int \rho(\mathbf{r})\left[\ln\frac{\rho(\mathbf{r})}{z} - 1 + \beta V_{\text{wall}}(\mathbf{r})\right]d\mathbf{r}\\
> &+ F_{\text{crowd}}[\rho]
> \end{aligned}$$
{: .block-definition }

Each part has a simple meaning. The term $$\rho\,(\ln\rho - 1)$$ is the entropy of molecules that ignore each other, with a minus sign, and it spreads the density out. The $$-1$$ appears because $$\rho$$ integrates to the average number of molecules and not to one. The term $$-\rho\ln z$$ rewards more molecules when the pressure is high. The term with $$V_{\text{wall}}$$ puts them where the walls attract. The last part, $$F_{\text{crowd}}$$, contains everything that the molecules do to each other.

If you know variational inference, this looks familiar. Let $$p$$ be the grand canonical distribution and $$\Xi$$ its normalizing constant. For any distribution $$q$$ over the number of molecules and their positions, the usual variational objective is $$\mathrm{KL}(q\,\|\,p) - \ln\Xi$$, and its minimum is $$-\ln\Xi$$, reached at $$q=p$$.

However, there is an important difference. Here, we do not optimize over $$q$$ but only over $$\rho$$, which tells us nothing about how the molecules are arranged relative to each other. How can the minimum still be exact? We can carry out the same minimization in two stages. First, for a given density $$\rho$$, consider all the distributions $$q$$ with this density and take the smallest value of the objective. The result depends only on $$\rho$$, and this is what we call $$\beta\,\Omega[\rho]$$. Then, we minimize over $$\rho$$. Since every $$q$$ belongs to some density, we do not miss the optimum.

Of course, the first stage is as difficult as the original problem. Classical DFT hides this difficulty in $$F_{\text{crowd}}$$. Fortunately, the walls contribute $$\int \rho\,\beta V_{\text{wall}}\,d\mathbf{r}$$ for every $$q$$ with density $$\rho$$, so they do not affect the first stage. Hence, once we have $$F_{\text{crowd}}$$ for a given gas and temperature, we can use it for every material.

### A fixed-point iteration for the density

How do we find the minimum? At the minimum, the derivative of $$\beta\Omega$$ with respect to the density at every point is zero:

$$\ln\frac{\rho(\mathbf{r})}{z} + \beta V_{\text{wall}}(\mathbf{r}) + c(\mathbf{r};\rho) = 0, \qquad c(\mathbf{r};\rho) = \frac{\delta F_{\text{crowd}}}{\delta\rho(\mathbf{r})}$$

Solving for the density gives

$$\rho(\mathbf{r}) = z\,\exp\Big[-\beta V_{\text{wall}}(\mathbf{r}) - c(\mathbf{r};\rho)\Big]$$

Comparing this expression with the low-pressure limit, we have an additional term $$c(\mathbf{r};\rho)$$. We can interpret it as the free energy cost, in units of $$k_BT$$, of adding a molecule at $$\mathbf{r}$$ due to its interaction with the other molecules. For example, this cost is high in a crowded region and can be negative when attractive interactions dominate.

Since this additional term itself depends on the density, we obtain a fixed-point equation. We can solve it iteratively as follows.

1. Initialize the density using the low-pressure approximation, capped at a value that physically fits.
2. Compute the crowding cost at every point.
3. Update the density with the formula, taking only a small step.
4. Repeat until the density stops changing.

Without the cap, the first step would already fail at high pressure. In the tube, the low-pressure approximation puts more than one bead into a space that fits only one, and the crowding cost of such a density is undefined. In the following figure, we therefore cap the density at 0.5 beads per unit length.

{% include animation.liquid path="assets/img/blog/ads_relax.webp" still="assets/img/blog/ads_relax-still.webp" alt="Left: a teal density curve in the tube moves step by step onto the purple Monte Carlo histogram. Right: the number of beads inside, which starts far too high, drops to 4 beads because of the cap, and settles on the Monte Carlo value of 4.9 after 74 steps." caption="Classical DFT in the tube, at a pressure between the medium and the high one of the earlier figures. The first frame shows the shortcut without crowding, which is far off the chart. Capping it gives the flat line at step 1, which is then corrected step by step. After 74 steps it lies on the Monte Carlo average (purple), including the dips and the ripples. Right: the number of beads inside, which is the area under the teal curve." %}

Here, each iteration updates the density function itself. After 74 iterations, the integral of the density gives 4.887 beads, compared to 4.886 obtained from a long Monte Carlo simulation.

### What is the functional?

The loop runs only if we can compute the cost, and for this we need $$F_{\text{crowd}}$$. The other part of $$\Omega$$ is known exactly. Everything difficult sits in $$F_{\text{crowd}}$$, which papers call the **excess free energy functional**. The two-stage argument shows that it exists and that it does not depend on the walls, but it does not give us a formula. For beads on a line, <span id="cite-percus1976"></span>[Percus (1976)](#ref-percus1976) found the exact form, and this is why the teal curve above lands on the Monte Carlo result.

For realistic three-dimensional molecular systems, we generally do not have access to the exact functional. Hence, even if the above iteration converges, the resulting density can differ systematically from the true equilibrium density. This distinction becomes important when using classical DFT calculations as training data.

### Two routes to one density

The tube made both methods easy to draw, but we are interested in real materials. There, the two methods look like this, for carbon dioxide in a crystal with long hexagonal channels:

{% include figure.liquid loading="lazy" path="assets/img/blog/adsorption_gcmc_cdft_particle_density.png" class="img-fluid" zoomable=true alt="Panel a: Monte Carlo deletes, inserts, moves and rotates carbon dioxide molecules in a crystal with hexagonal channels, and averages the number of molecules over many snapshots. Panel b: classical DFT turns a faint initial density into a converged density along the channel walls, whose integral is the uptake. Panel c: the Monte Carlo snapshots are averaged into a density that also follows the channel walls." caption="Two routes to the density of gas in a crystal. (a) Monte Carlo collects snapshots of molecules, and the average count is the uptake. (b) Classical DFT starts from a guess and iterates to the converged density, and its integral is the uptake. (c) Averaging the Monte Carlo snapshots on a grid gives a density too, so the two methods can be compared point by point. The label “mean-field approx.” in (b) refers to the approximate functionals used in three dimensions. Adapted from our MADField project." %}

Each panel has a partner in the tube. Panel (a) is the row of beads that changes move by move. Carbon dioxide is a rod and not a ball, so the moves also rotate it. Panel (b) is the teal curve that settles step by step. Panel (c) is the histogram that grows under the beads.

The uptake can be read from either route, by counting molecules or by integrating the density. **The density is the common language of the two methods.** We will use it to compare them, and later to train a model on both.

## Comparison of GCMC and Classical DFT

How much do the two methods differ in practice? Let us now come back to methane adsorption in MOF-5. I implemented both methods using the same crystal structure, interaction parameters, and temperature. For classical DFT, I used a hard-sphere functional with a mean-field approximation for the attractive interactions between methane molecules.

{% include figure.liquid loading="lazy" path="assets/img/blog/ads_isotherm.svg" class="img-fluid" zoomable=true alt="Left: methane isotherms in MOF-5. Without crowding the uptake rises almost in a straight line; classical DFT bends and reaches 131 molecules at 100 bar; Monte Carlo reaches 116. Right: the fraction of accepted insertions falls from 33 percent in a nearly empty cell to 5 percent at 116 molecules." caption="Methane in MOF-5 at 298 K. Left: the isotherm from the shortcut without crowding, from classical DFT with a simple functional, and from Monte Carlo. Right: the fraction of insertions that Monte Carlo accepts, which falls as the cell fills." %}

At 1 bar, the three methods give similar estimates since the interactions between methane molecules are negligible. As we increase the pressure, the low-pressure approximation continues to predict an almost linear increase in uptake.

You might notice that below about 40 bar, classical DFT predicts a larger uptake than the low-pressure approximation. If we only corrected for crowding, the uptake should decrease. However, the low-pressure approximation also neglects the attraction between methane molecules, which draws additional molecules into the pores. At 10 bar, the two effects nearly cancel in the Monte Carlo result. My functional overestimates the attraction, so its curve lies above the others until crowding takes over.

**Monte Carlo becomes slow.** At 1 bar, where the cell is nearly empty, one insertion in three is accepted. At 100 bar it is one in twenty, because most random positions are already taken. The answer is still right, but each useful sample costs more. For larger molecules or tighter pores, almost every insertion fails, and special moves are needed. The statistical error here is below 0.2 molecules at every pressure, because methane is small and the pores of MOF-5 are wide.

**Classical DFT is biased.** It finds 29% too many molecules at 35 bar and 13% too many at 100 bar. The reason is in my simple functional. It lets each molecule feel the *average* attraction of the density around it. In a small pocket that holds one molecule at most, that average includes the molecule itself, so the molecule attracts itself. The cost comes out too low, and the pocket fills too early.

Better functionals reduce this error. A common one is based on **PC-SAFT**, an equation of state for real fluids (<span id="cite-gross2001"></span>[Gross and Sadowski, 2001](#ref-gross2001); <span id="cite-sauer2017"></span>[Sauer and Gross, 2017](#ref-sauer2017)), and it has been tested against GCMC on porous materials (<span id="cite-dufour2025"></span>[Dufour-Decieux et al., 2025](#ref-dufour2025)). So the size of the error in my figure belongs to my functional, not to classical DFT in general. However, some error typically remains in three dimensions, since the exact functional is unknown.

The isotherm only compares the totals. Do the two methods at least agree on *where* the molecules are?

{% include figure.liquid loading="lazy" path="assets/img/blog/ads_slices.svg" class="img-fluid" zoomable=true alt="Six maps of methane density in MOF-5, at 1 bar and 65 bar, from the shortcut, classical DFT and Monte Carlo. At 1 bar all three look alike. At 65 bar the shortcut is much too dark, while classical DFT and Monte Carlo show the same pattern with 120 and 101 molecules." caption="The density of methane in one cell of MOF-5, averaged through the cell from front to back. Darker means more molecules. Each row has its own color scale, so we can compare the three methods within a row, but not the two pressures. The white holes are the metal clusters, where no methane fits. The number in each map is the uptake. Top: 1 bar. Bottom: 65 bar." %}

At 1 bar, all three methods predict high densities near the metal clusters. At 65 bar, the low-pressure approximation continues to increase the density at these sites. In contrast, both classical DFT and GCMC predict that additional molecules occupy other regions of the pore as these sites become saturated.

The last two maps at 65 bar show nearly the same pattern, and the correlation between the two densities is 0.995. The totals are 120 and 101. **In this example, classical DFT gets the picture right and the total wrong.** This suggests how to train a model on both.

## What Should a Model Predict?

If we would like to screen a large number of materials, a natural approach is to train a regression model to predict the uptake given the structure of a material and the adsorption conditions. How much information do we lose by using only the uptake as supervision?

{% include figure.liquid loading="lazy" path="assets/img/blog/ads_twins.svg" class="img-fluid" zoomable=true alt="Two tubes at the same pressure hold 2.1 beads each. In the first the beads gather at the walls, in the second they gather in the middle. Their isotherms lie almost on top of each other." caption="Two tubes with different walls. Left: in tube 1 the beads gather at the ends, and in tube 2 they gather in the middle. Right: their isotherms are almost the same at every pressure." %}

In the first tube, the beads are attracted to the two ends, whereas in the second tube, they are attracted to the center. Despite this difference, the maximum discrepancy between their isotherms is only 0.09 beads. Hence, two materials with almost identical uptake can have very different adsorption sites.

To keep this information, we can predict the density $$\rho(\mathbf{r})$$ and integrate it. This has three advantages:

- **It is a richer label.** One simulation gives one uptake, but a value of the density at every point of the cell.
- **It is mostly local.** The density at a point depends mainly on the nearby atoms and the nearby gas. The uptake depends on the whole cell.
- **It can be inspected.** The map shows which part of the pore holds the gas.

Note that $$\langle N\rangle$$ is the integral of the density. If we normalize the density to integrate to one, as we typically do in generative modeling, we lose precisely the quantity we would like to predict. We therefore need to learn both the spatial distribution and its normalization.

Which of the two simulation methods should we use to generate the training data? We can reduce the sampling error of GCMC by running longer simulations, which can be computationally expensive. Classical DFT is typically cheaper, but increasing the number of iterations does not resolve the error due to the approximate functional.

An observation from the previous section is that even when classical DFT overestimates the uptake, it can still identify the relevant adsorption sites. This suggests pretraining a model on a large number of classical DFT calculations and fine-tuning it on a smaller GCMC dataset. In our recent work on [MADField](/blog/2026/madfield-adsorption/) ([Kim et al., 2026](https://arxiv.org/abs/2606.21284)), we used this approach to predict density fields and integrated them to screen materials for methane storage.

Of course, both approaches depend on the choice of the potential energy function and typically assume a rigid, defect-free crystal. Even if we perfectly reproduce the GCMC results, we still inherit these assumptions.

## What the Experiment Reports

In the end, a prediction has to be compared with a measurement, and here one more detail matters. The simulation counts every molecule in the cell, and so does a model trained on it. This is the **absolute uptake**. An experiment usually cannot count the molecules inside the pores. A common procedure is to let a known amount of gas into a container with the sample and measure the final pressure. From this pressure, we can compute how much gas the open space would hold if the walls did not attract it. The rest of the gas must be there because of the attraction. The experiment therefore measures how much *more* gas the sample holds than the same open space would hold without any attraction. This is the **excess uptake** (<span id="cite-myers2002"></span>[Myers and Monson, 2002](#ref-myers2002)):

$$N_{\text{excess}} = \langle N\rangle - \rho_{\text{gas}}\,V_{\text{open}}$$

Here $$\rho_{\text{gas}}$$ is the density of the gas outside, and $$V_{\text{open}}$$ is the open volume of the cell. For MOF-5 it is 81% of the cell in our model.

{% include figure.liquid loading="lazy" path="assets/img/blog/ads_excess.svg" class="img-fluid" zoomable=true alt="Absolute and excess uptake of methane in MOF-5 against pressure. The absolute uptake keeps rising to 116 molecules at 100 bar. The excess uptake flattens at about 77 near 80 bar and then falls slightly." caption="Absolute uptake (purple) and excess uptake (rose) for methane in MOF-5, from the same Monte Carlo runs. The shaded gap is the gas that would fill the open space anyway." %}

The two curves start together and then separate. The absolute uptake keeps rising. The excess uptake is flat near 80 bar and then falls. The pore is not losing gas there. The gas outside is getting denser faster than the gas inside.

A model trained on one of these numbers should not be scored on the other. At 100 bar they differ by 41 molecules out of 116.

Which number should we use for storage? When we empty a tank, all the gas in the pores can leave, no matter whether it was attracted by the walls. We therefore use the absolute uptake. However, some gas remains at the pressure at which we have to refill the tank. The relevant number is the **working capacity**: the absolute uptake when the tank is full minus the absolute uptake when it counts as empty. For methane the usual pressures are 65 and 5.8 bar. For MOF-5 our isotherm gives about 85 molecules per cell, or roughly 184 cm³ of gas (at standard conditions) per cm³ of crystal.

## Summary

In this post, we considered how to compute the uptake of a gas in a porous material at a given temperature and pressure. In the low-pressure limit, we only need to evaluate the interaction between a single molecule and the adsorbent. At higher pressures, we also need to account for interactions among the adsorbate molecules.

GCMC accounts for these interactions by sampling configurations with a varying number of molecules, although inserting a molecule becomes increasingly difficult at high densities. Classical DFT directly optimizes the density using an approximate functional. The density obtained from either method gives us both the adsorption sites and, upon integration, the absolute uptake. When comparing with experimental measurements of excess uptake, we need to subtract the contribution of the bulk gas occupying the accessible volume.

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

The bead centers move in $$[0,8]$$ with wall energy $$-2.5\,(e^{-x/0.6}+e^{-(8-x)/0.6})\,k_BT$$. If the reservoir is a line of the same beads with density $$b$$, its activity is $$z=\frac{b}{1-b}e^{b/(1-b)}$$. Low, medium and high pressure mean $$b=0.05$$, $$0.3$$ and $$0.6$$, and the DFT movie uses $$0.5$$. In the movie, the first density has 0.5 beads per unit length everywhere, i.e., 4 beads in total. Percus' functional in units of $$k_BT$$ is

$$F_{\text{crowd}}[\rho] = -\int \rho(x)\,\ln\left(1-\int_{x-1}^{x}\rho(y)\,dy\right)dx$$

The inner integral is the chance that the space just before $$x$$ is taken. It has to stay below one, which is why the first density has to be capped. The low-pressure approximation exceeds $$z = 2.7$$ everywhere at this pressure. It shows why the functional must look at a neighborhood: a version that uses only the density at the point $$x$$ gives 4.32 beads instead of 4.89 for the movie.

<div class="table-responsive" markdown="1">

| Pressure | Exact | Classical DFT | Monte Carlo | No crowding | Insertions accepted |
|---|---:|---:|---:|---:|---:|
| Low | 0.683 | 0.683 | 0.682 | 0.82 | 41% |
| Medium | 3.242 | 3.242 | 3.240 | 9.67 | 38% |
| High | 5.675 | 5.673 | 5.671 | 98.8 | 7% |

</div>

### Methane in MOF-5

- **Crystal.** The cubic cell of <a href="#ref-eddaoudi2002">Eddaoudi et al.</a>, 25.832 Å wide, with 424 atoms that do not move.
- **Energies.** Lennard-Jones parameters for the framework from <span id="cite-dubbeldam2007"></span>[Dubbeldam et al. (2007)](#ref-dubbeldam2007). Methane is one bead (158.5 K, 3.72 Å). Pairs use Lorentz-Berthelot mixing, cut at 12 Å and shifted.
- **Reservoir.** Pressure is converted to fugacity and gas density with the Peng-Robinson equation (<span id="cite-peng1976"></span>[Peng and Robinson, 1976](#ref-peng1976)).
- **Monte Carlo.** 12 million moves per pressure, of which the first fifth is discarded. Densities are averaged over the symmetries of the crystal.
- **Functional.** White Bear hard-sphere theory (<span id="cite-roth2002"></span>[Roth et al., 2002](#ref-roth2002); <span id="cite-roth2010"></span>[Roth, 2010](#ref-roth2010)) in an antisymmetrized form that stays stable in tight spots (<span id="cite-rosenfeld1997"></span>[Rosenfeld et al., 1997](#ref-rosenfeld1997)), plus the average Lennard-Jones attraction, on a grid of 96³ points.
- **Checks.** The helium void fraction is 0.8038, against 0.8035 in an example of the RASPA package (<span id="cite-dubbeldam2016"></span>[Dubbeldam et al., 2016](#ref-dubbeldam2016); <span id="cite-ran2024"></span>[Ran et al., 2024](#ref-ran2024)) with the same parameters. Pure methane at 35 and 100 bar comes out 4% and 10% less dense than the Peng-Robinson equation gives, mostly because the attraction is cut and shifted. These programs are for illustration. For research, use an established package.
- **Units.** One molecule per cell of MOF-5 equals 2.16 cm³ of gas at standard conditions per cm³ of crystal.

The numbers behind the isotherm figure, in molecules per cell:

<div class="table-responsive" markdown="1">

| Pressure | No crowding | Classical DFT | Monte Carlo | Insertions accepted |
|---:|---:|---:|---:|---:|
| 1 bar | 2.7 | 2.8 | 2.7 | 33% |
| 10 bar | 26.7 | 32.6 | 26.6 | 28% |
| 35 bar | 88.6 | 96.5 | 74.6 | 13% |
| 65 bar | 155 | 120 | 101 | 7% |
| 100 bar | 224 | 131 | 116 | 5% |

</div>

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
