---
layout: post
title: "Filling a Pore: Gas Adsorption for ML Researchers"
date: 2026-05-21
last_updated: 2026-12-31
description: "How much gas fits in a pore? Isotherms, and two derivations: grand canonical Monte Carlo and classical density functional theory."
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

For these applications, we would like to predict how much gas a given MOF can hold. To discuss this, let me first introduce some terminology commonly used in the literature.

The accumulation of gas molecules on a surface is called **adsorption**. We refer to the solid as the **adsorbent** and the gas being adsorbed as the **adsorbate**. In the above example, MOF-5 and methane correspond to the adsorbent and the adsorbate, respectively.

The amount of gas adsorbed at a given temperature and pressure is called the **uptake**. By varying the pressure while fixing the temperature, we obtain a curve called an **isotherm**, shown on the right in the animation.

For gas storage, we should compare the uptake with the amount of gas in an empty tank. How much do we gain by introducing the adsorbent? In our simulation, a unit cell of MOF-5 contains approximately 75 methane molecules at 35 bar. An empty box of the same volume at the same temperature and pressure contains only about 16 molecules. Interestingly, even though the framework occupies part of the volume available to the gas, we can store almost five times as many molecules.

From an ML perspective, predicting the uptake seems to be a scalar regression problem. However, the uptake is the integral of a more informative quantity, the equilibrium density field $$\rho(\mathbf{r})$$, which gives the average number of molecules per unit volume at position $$\mathbf{r}$$. In particular, knowing the density also tells us where the molecules tend to be adsorbed.

In this post, I will introduce two widely used approaches for computing this density. **Grand canonical Monte Carlo** (GCMC) estimates the density by sampling molecular configurations, whereas **classical density functional theory** (cDFT) directly optimizes over density functions. Both approaches are used to generate training data for ML models, and it is useful to understand the assumptions made in generating these labels.

To see whether a method gives the right density, we need a case where we know the answer. We will therefore first consider a one-dimensional example, a narrow tube in which the molecules line up in a single row. For this example, we can compute the exact solution and use it to check both methods. We will then apply them to the methane adsorption problem introduced above.

## How Does Pressure Affect Adsorption?

In MOF-5, the uptake increased with the pressure outside the crystal. How does the pressure outside determine the number of molecules inside? This is easier to see in the one-dimensional example. Consider a tube with a length of nine, holding a single row of beads of diameter 1. The beads cannot overlap, so at most nine of them fit. The two end walls attract the beads, as the surface of a pore attracts methane.

The tube is in contact with a large supply of gas, called the **reservoir**. Beads arrive from the reservoir at any free spot, and beads inside leave. We do not ask how a bead reaches a spot in the middle, since the equilibrium does not depend on the route. The number of beads inside is therefore not something we choose. We fix the volume, the temperature, and the pressure of the reservoir, and the number is the outcome. It changes all the time, and settles where the two flows balance.

{% include figure.liquid loading="lazy" path="assets/img/blog/ads_balance.svg" class="img-fluid" zoomable=true alt="Left: departures rise in a straight line with the number of beads inside, while arrivals fall, with one arrival curve for low, medium and high pressure. Right: the distribution of the number of beads for the three pressures, with peaks at 0, 3 and 6." caption="Left: departures (rose) grow with the number of beads inside, because every bead can leave. Arrivals (amber) fall, because there is less room for a new bead. Higher pressure lifts the arrivals, and the crossing moves to the right. Right: the number of beads fluctuates around the crossing." %}

For example, consider the intermediate pressure in the left panel. When there is only one bead in the tube, the arrival rate is higher than the departure rate. With five beads, the opposite holds. The two rates become approximately equal at three beads, which is also the mode of the distribution in the right panel.

In this description, pressure enters in only one place: it multiplies the arrivals. What matters for the equilibrium is the ratio between the arrival and departure rates. When we introduce Monte Carlo below, we will use different rates with the same ratio.

For a dilute gas, the arrival rate is proportional to the pressure. At high pressure, the molecules in the reservoir also interact with each other, so doubling the pressure does not exactly double the arrivals. Instead of the pressure, papers therefore use one of the following three quantities, which all describe the same knob:

- The **activity** $$z$$ is the number of beads per volume that the reservoir offers. For a dilute gas it is simply the density of the gas.
- The **chemical potential** $$\mu$$ is the change in the free energy of the reservoir when we add one molecule to it. In units of $$k_BT$$, it is the same knob on a logarithmic scale: $$\mu=\log z$$, i.e., $$z=e^{\mu}$$.[^mu]
- The **fugacity** $$f$$ is the same knob in units of pressure: $$z=f/k_BT$$. For a dilute gas it equals the pressure. For methane at 100 bar, it is about 82 bar.

So far, we have only considered the number of beads. We would also like to know where they are, so we need a distribution over both the number and the positions. Let us denote a configuration by

$$x=(n,\mathbf{r}_1,\dots,\mathbf{r}_n)$$

where $$n$$ is the number of molecules and $$\mathbf{r}_i$$ is the position of the $$i$$-th molecule. Which configurations are likely? This depends on their energy. The molecules interact with each other and with the material, so the energy has two parts:

$$U(x)=\note{amber}{\sum_{i<j}u(\mathbf{r}_i,\mathbf{r}_j)}{gas–gas}+\note{gray}{\sum_{i}v(\mathbf{r}_i)}{framework}$$

Here, $$u$$ is the interaction between two gas molecules, and $$v(\mathbf{r})$$ is the energy of a single molecule at position $$\mathbf{r}$$ due to the whole framework, which we assume to be rigid. In the tube, $$u$$ is infinite if two beads overlap and zero otherwise, and $$v$$ is the attraction of the two end walls. From now on, we measure every energy in units of $$k_BT$$, so that a Boltzmann factor is simply $$e^{-U}$$.

If the tube were closed, $$n$$ would be fixed and the Boltzmann factor $$e^{-U(x)}$$ would be all we need. In our case, each molecule inside the pore has been taken out of the reservoir. By the definition of the chemical potential, removing $$n$$ molecules changes the free energy of the reservoir by $$-\mu n$$. We add this to the energy of the configuration:

$$E(x)=U(x)-\mu n$$

The Boltzmann factor of this energy gives the distribution over configurations with any number of molecules.

> **Grand canonical distribution.** At fixed volume, temperature and chemical potential,
>
> $$\pi(x)\propto\frac{e^{-E(x)}}{n!}$$
{: .block-definition }

The $$n!$$ is there because the molecules are identical. When we integrate over the positions $$\mathbf{r}_1,\dots,\mathbf{r}_n$$, we visit each arrangement $$n!$$ times, once for every way of labeling the molecules. (<a href="/blog/2026/ensembles-thermostats-barostats/">An earlier post</a> explains where such ensembles come from.)

Since $$e^{\mu n}=z^n$$, each molecule brings a factor $$z$$. This is how a higher pressure favors configurations with more molecules, just as it multiplied the arrivals above.

For ML readers, this is an energy-based model over sets of variable size. The **uptake** is the average number of molecules under it:

$$N=\mathbb{E}_{\pi}[n]$$

The two methods below are two ways to compute this average. For the tube, we can also compute it exactly. Since the beads keep their order, we can integrate over their positions one bead at a time.

## Adsorption in the Low-Pressure Limit

For a real material, we cannot compute this average exactly, because the gas–gas term couples all the molecules. Let us first see what we obtain without it. This is the low-pressure limit, where we can neglect the interaction between gas molecules, i.e., $$u=0$$. In this case, $$E(x)=\sum_i\left(v(\mathbf{r}_i)-\mu\right)$$, and the grand canonical distribution becomes a product.

$$\pi(x) \propto \frac{1}{n!}\prod_{i=1}^n e^{\mu-v(\mathbf{r}_i)}$$

What is the average number of molecules at each position? Let $$Q = \int e^{\mu-v(\mathbf{r})}\,d\mathbf{r}$$. Integrating over the positions gives $$\pi(n) \propto Q^n/n!$$, which is a Poisson distribution with mean $$Q$$. Given the number of molecules, each of them is located at $$\mathbf{r}$$ with probability density $$e^{\mu-v(\mathbf{r})}/Q$$. Multiplying the average number by this probability density, $$Q$$ cancels and we obtain the density.

$$\rho(\mathbf{r}) = e^{\mu-v(\mathbf{r})}$$

This looks like a Boltzmann distribution without its normalizing constant. The constant is missing because $$\rho$$ also determines how many molecules there are, so it should not integrate to one. The density is large where the wall attracts and zero where the wall is in the way. Its integral over the pore is the uptake:

$$N = \int \rho(\mathbf{r})\,d\mathbf{r}$$

This identity holds in general, not only for a thin gas, and we will use it throughout.

In the low-pressure limit, computing the density simply amounts to evaluating the energy of a single molecule at each position. This approximation is a shortcut that ignores the crowding of the molecules, so we label it "no crowding" in the figures below. How accurate is this approximation as we increase the pressure?

{% include figure.liquid loading="lazy" path="assets/img/blog/ads_alone.svg" class="img-fluid" zoomable=true alt="Density in the tube at low and high pressure. At low pressure the dashed no-crowding curve nearly matches the exact one, 0.8 against 0.7 beads. At high pressure it is far above the exact density, 99 against 5.7 beads." caption="The density of beads in the tube. Dashed: each bead sees only the walls. Purple: the exact answer. At low pressure they nearly agree. At high pressure the shortcut puts 99 beads in a tube that has room for nine." %}

At high pressure, the above approximation assigns a nonzero probability to configurations in which multiple beads overlap. In the exact solution, we observe a decrease in density next to the peak at each wall, followed by smaller oscillations. This is because a bead located near a wall excludes other beads within one diameter, which in turn affects the distribution of the remaining beads.

Hence, the main difficulty is to account for the interaction among the adsorbate molecules, in particular the **crowding** due to their finite size. Let us see how GCMC and classical DFT address this issue.

## Grand Canonical Monte Carlo: Count the Molecules

We know the grand canonical distribution up to a constant, so we can estimate any average under it using Markov chain Monte Carlo. The first method draws samples by proposing small random changes. Since the number of molecules is also random, the changes include adding and removing molecules. This is **grand canonical Monte Carlo**, or GCMC (<span id="cite-adams1975"></span>[Adams, 1975](#ref-adams1975)). Each step proposes one of three moves:

1. **Move** a molecule by a small distance.
2. **Insert** a new molecule at a random position.
3. **Delete** a randomly chosen molecule.

If we accepted every proposal, the molecules would soon overlap. To sample from $$\pi$$, we use the Metropolis-Hastings rule. Suppose that the current configuration is $$x$$ and that we propose $$x'$$ with probability $$q(x'\mid x)$$. We accept the proposal with probability

$$\min\left(1,\;\frac{\pi(x')\,q(x\mid x')}{\pi(x)\,q(x'\mid x)}\right)$$

The normalizing constant of $$\pi$$ cancels in this ratio, so we only need $$E$$ and the $$n!$$. Let us compute the ratio for each of the three moves. We write $$\Delta U=U(x')-U(x)$$ for the change of energy and $$V$$ for the volume of the cell.

**Move.** The number of molecules does not change, so neither $$\mu n$$ nor $$n!$$ does. Moving a molecule from one place to another is as likely to be proposed as moving it back. The ratio is therefore $$e^{-\Delta U}$$.

**Insert.** The number of molecules goes from $$n$$ to $$n+1$$, so the energy $$E$$ changes by $$\Delta U-\mu$$ and

$$\frac{\pi(x')}{\pi(x)}=\frac{n!}{(n+1)!}\,e^{-(\Delta U-\mu)}=\frac{e^{\mu}}{n+1}\,e^{-\Delta U}$$

Next, the proposals. The insertion picks a position uniformly in the volume, with probability density $$1/V$$, and puts the new molecule at a random place in the list of $$n+1$$ molecules, with probability $$1/(n+1)$$. The deletion that undoes it has to pick this molecule among the $$n+1$$, also with probability $$1/(n+1)$$. If we attempt insertions and deletions equally often, then

$$\frac{q(x\mid x')}{q(x'\mid x)}=\frac{1/(n+1)}{(1/V)\cdot 1/(n+1)}=V$$

The product of the two ratios is $$\frac{zV}{n+1}e^{-\Delta U}$$, where $$z=e^{\mu}$$.

**Delete.** Deleting one of $$n$$ molecules undoes an insertion into $$n-1$$ molecules. We take the inverse of the previous ratio, with $$n$$ replaced by $$n-1$$ and the opposite sign of $$\Delta U$$, and obtain $$\frac{n}{zV}e^{-\Delta U}$$.

> **Acceptance rule.** With $$n$$ molecules before the proposal, accept it with probability
>
> $$\begin{aligned}
> \text{move:}\quad & \min\left(1,\; e^{-\Delta U}\right)\\
> \text{insert:}\quad & \min\left(1,\; \frac{zV}{n+1}\,e^{-\Delta U}\right)\\
> \text{delete:}\quad & \min\left(1,\; \frac{n}{zV}\,e^{-\Delta U}\right)
> \end{aligned}$$
{: .block-lemma }

The rule contains the balance between arrivals and departures. A higher pressure raises $$z$$, which helps insertions and hinders deletions. In the tube, we put the whole effect into the arrivals, but the ratio of the two rates, and hence the equilibrium, is the same. A new molecule near an attractive wall lowers the energy, so it is likely to be accepted. A new molecule on top of another one has a huge energy, so it is rejected.

{% include animation.liquid path="assets/img/blog/ads_moves.webp" still="assets/img/blog/ads_moves-still.webp" alt="Purple beads in a transparent tube. Beads are moved, inserted and deleted; accepted proposals are teal and rejected ones are rose. Below, a histogram of bead positions grows from a few bars into the exact density, with peaks at the walls." caption="Grand canonical Monte Carlo in the tube at medium pressure. Teal proposals are accepted and rose ones are rejected. Below: the average density of beads so far. After the first moves, the movie switches to a time lapse, and the bars approach the exact density (dashed)." %}

Watch the two parts of the movie together. The top shows one state at a time. The bottom counts how often each place was occupied. After two moves the histogram is a few isolated bars. After many thousands of moves it is the density $$\rho(\mathbf{r})$$, and its area is the uptake.

In formulas, suppose that we record $$M$$ configurations $$x_1,\dots,x_M$$ along the chain, and let $$n_m$$ be the number of molecules in the $$m$$-th one. The uptake is estimated by the average count,

$$N=\mathbb{E}_{\pi}[n]\approx\frac{1}{M}\sum_{m=1}^{M}n_m$$

and the density by the average count in a small box around each position, divided by the volume of the box.

Note that if we reject a proposal, we need to include the current configuration once more when computing the average. Otherwise, we would underestimate the probability of configurations with a high rejection rate.

Given the potential energy function and assuming that the Markov chain is ergodic, GCMC gives an asymptotically exact estimate even in the presence of strong interactions. For example, the estimated number of beads in the tube is 3.240, compared to the exact value of 3.242.

## Classical DFT: Solve for the Density

So far, we have estimated the equilibrium density by first sampling the positions of all the molecules and then averaging over the samples. Can we directly compute the equilibrium density without sampling the molecular configurations?

This is the idea behind **classical density functional theory** (<span id="cite-evans1979"></span>[Evans, 1979](#ref-evans1979)). If you have read my previous post on DFT in quantum chemistry, the formulation will look quite familiar. The main difference is that we are interested in the density of classical gas molecules, whereas in quantum chemistry we were interested in the electron density.

To solve for the density, we need a property that singles it out among all possible densities. We will obtain it in two steps. First, we write the grand canonical distribution as the solution of an optimization problem over distributions. Then, we turn it into an optimization problem over densities.

### From distributions to densities

Consider any distribution $$\nu$$ over configurations, which we call a trial distribution. We look for the one that solves

$$\min_{\nu}\left\{\note{gray}{\mathbb{E}_{\nu}[E]}{energy}-\note{gray}{S[\nu]}{entropy}\right\},\qquad S[\nu]=-\mathbb{E}_{\nu}\left[\log\left(n!\,\nu(x)\right)\right]$$

The first term prefers configurations with a low energy. The second term is the entropy, which prefers to spread the probability over many configurations. The $$n!$$ appears for the same reason as before: the molecules are identical.

If you know variational inference, this looks familiar. Let $$\Xi$$ be the normalizing constant of $$\pi$$, so that $$E(x)=-\log\left(n!\,\pi(x)\right)-\log\Xi$$. Inserting this into the objective, the two $$n!$$ cancel and we get

$$\mathbb{E}_{\nu}[E]-S[\nu]=\mathbb{E}_{\nu}\left[\log\frac{\nu(x)}{\pi(x)}\right]-\log\Xi=\mathrm{KL}(\nu\,\|\,\pi)-\log\Xi$$

The KL divergence is smallest when $$\nu=\pi$$. Hence, the grand canonical distribution is the solution.

So far, we have not gained anything, since a distribution over all configurations is what we wanted to avoid. However, we only need its density. Let us therefore carry out the same minimization in two stages. First, fix a density $$\rho$$ and consider only the trial distributions with this average density, which we write as $$\nu\to\rho$$. The smallest value of the objective among them depends only on $$\rho$$:

$$\Omega[\rho]=\min_{\nu\to\rho}\left\{\mathbb{E}_{\nu}[E]-S[\nu]\right\}$$

This is called the **grand potential**. It is a functional, i.e., it takes a whole density and returns one number. Second, we minimize it over the density.

> **Classical DFT.** The equilibrium density is the solution of
>
> $$\min_{\rho}\,\Omega[\rho]$$
{: .block-definition }

There is no approximation here. Every trial distribution has some density, so finding the best one for each density and then the best density covers all of them. The overall winner is $$\pi$$, and the density we find is the density of $$\pi$$.

The first stage searches among many distributions that share one density. To see how they can differ, the following figure shows two of them for the tube, with five configurations each.

{% include figure.liquid loading="lazy" path="assets/img/blog/ads_sharing.svg" class="img-fluid" zoomable=true alt="Five configurations of beads in the tube from each of two distributions. On the left the beads are placed independently and some of them overlap. On the right they never overlap. The density drawn below is the same for both." caption="Two trial distributions for the tube with the same average density. Left: the number of beads and their positions are drawn independently, so some beads overlap (rose). Right: configurations from the grand canonical distribution, in which beads never overlap. Averaged over many configurations, both give the density at the bottom." %}

On the left, we first draw the number of beads from a Poisson distribution and then place each bead independently according to the density. On the right, we draw from the grand canonical distribution. If we only saw the density, we could not tell them apart. But the objective can: a configuration with overlapping beads has infinite energy, so the distribution on the left has an infinite value. For this density, the distribution on the right attains the minimum.

### Which part is hard?

The first stage is as difficult as the original problem, since it still searches over distributions. Do we really need this search for every part of the energy? Let us write out the energy of a configuration:

$$E(x)=\note{amber}{\sum_{i<j}u(\mathbf{r}_i,\mathbf{r}_j)}{gas–gas}+\note{gray}{\sum_i v(\mathbf{r}_i)}{framework}-\note{gray}{\mu n}{reservoir}$$

The last two terms are simple. A small box $$d\mathbf{r}$$ at $$\mathbf{r}$$ contains $$\rho(\mathbf{r})\,d\mathbf{r}$$ molecules on average, and each of them contributes $$v(\mathbf{r})$$. Adding up the boxes, we obtain

$$\mathbb{E}_{\nu}\left[\sum_i v(\mathbf{r}_i)\right]=\int v(\mathbf{r})\,\rho(\mathbf{r})\,d\mathbf{r},\qquad \mathbb{E}_{\nu}[\mu n]=\mu\int\rho(\mathbf{r})\,d\mathbf{r}=\mu N$$

These are the same for every $$\nu$$ with density $$\rho$$, so we can take them out of the minimum. What remains to be minimized is the gas–gas energy minus the entropy:

$$\Omega[\rho]=\min_{\nu\to\rho}\left\{\mathbb{E}_{\nu}\left[\sum_{i<j}u(\mathbf{r}_i,\mathbf{r}_j)\right]-S[\nu]\right\}+\int v\rho\,d\mathbf{r}-\mu N$$

This is still a search over distributions, but there is one case in which we can solve it. Without interaction, i.e., $$u=0$$, the gas is called an ideal gas, and we are looking for the distribution with the largest entropy among those with density $$\rho$$. The candidate is the one on the left of the figure, which places the molecules independently:

$$\nu_{\rho}(x)=\frac{e^{-N}}{n!}\prod_{i=1}^n\rho(\mathbf{r}_i)$$

Its negative entropy is again a sum over the molecules, so we can compute it from the density alone. We call it $$F_{\mathrm{id}}$$:

$$F_{\mathrm{id}}[\rho]=\mathbb{E}_{\nu_\rho}\left[\log\left(n!\,\nu_\rho(x)\right)\right]=\mathbb{E}_{\nu_\rho}\left[\sum_i\log\rho(\mathbf{r}_i)\right]-N=\int\rho\,(\log\rho-1)\,d\mathbf{r}$$

No other distribution with this density does better. The average of $$\log(n!\,\nu_\rho)$$ is the same under every $$\nu$$ with density $$\rho$$, so the negative entropy of $$\nu$$ exceeds $$F_{\mathrm{id}}[\rho]$$ by exactly $$\mathrm{KL}(\nu\,\|\,\nu_\rho)\geq 0$$.

With the interaction, the minimum is different. We call the difference $$F_{\mathrm{gg}}[\rho]$$, where gg stands for gas–gas. Putting everything together, we arrive at

$$\Omega[\rho]=\note{gray}{F_{\mathrm{id}}[\rho]}{entropy}+\note{amber}{F_{\mathrm{gg}}[\rho]}{gas–gas}+\note{gray}{\int v\rho\,d\mathbf{r}}{framework}-\note{gray}{\mu N}{reservoir}$$

The following figure compares this with the energy of a configuration, term by term.

{% include figure.liquid loading="lazy" path="assets/img/blog/ads_terms.svg" class="img-fluid" zoomable=true alt="Top row: the energy of a configuration as zero plus a gas-gas sum plus a framework sum minus mu n. Arrows lead to the bottom row: the grand potential as F id plus F gg plus the integral of v rho minus mu N. The gas-gas term is marked as hard in general and the other three as known." caption="Top: the energy of one configuration. Bottom: the grand potential of a density, in the same order. The framework and the reservoir contribute plain averages. The first column has no energy, but it still contributes the entropy of independent molecules." %}

Reading the columns from left to right, $$F_{\mathrm{id}}$$ spreads the molecules out, $$F_{\mathrm{gg}}$$ contains everything that they do to each other, the framework term puts them where the walls attract, and the reservoir term rewards more molecules when the pressure is high. Three of them can be computed directly from the density. The whole difficulty of the first stage is in $$F_{\mathrm{gg}}$$.

Note that $$F_{\mathrm{gg}}$$ is not only an energy. In the tube, configurations without overlap have zero gas–gas energy, and yet for the density shared by the two distributions above we have $$F_{\mathrm{id}}=-6.41$$ and $$F_{\mathrm{gg}}=3.68$$. Here, $$F_{\mathrm{gg}}$$ is the entropy that the beads give up in order to avoid each other.

### Approximating the gas–gas term

Fortunately, the definition of $$F_{\mathrm{gg}}$$ involves neither the framework nor the reservoir. Hence, once we have it for a given gas and temperature, we can use it for every material and every pressure. But the definition is a search over distributions and not a formula that we can evaluate.

For beads on a line, <span id="cite-percus1976"></span>[Percus (1976)](#ref-percus1976) found the exact formula. For realistic three-dimensional molecules, we generally do not have one, and we replace $$F_{\mathrm{gg}}$$ by an approximation $$\widetilde{F}_{\mathrm{gg}}$$ that we can compute:

$$\widetilde{\Omega}[\rho]=F_{\mathrm{id}}[\rho]+\widetilde{F}_{\mathrm{gg}}[\rho]+\int v\rho\,d\mathbf{r}-\mu N$$

This is the only approximation in classical DFT. The other three terms are exact for any density. Papers call $$F_{\mathrm{gg}}$$ the **excess free energy functional**, and finding better approximations of it, such as the PC-SAFT functional that we will meet in the comparison below, is an active research area.

### Picard iteration

How do we find the minimum of $$\widetilde{\Omega}$$? At the minimum, changing the density slightly at any point $$\mathbf{r}$$ does not change the value, i.e., the functional derivative is zero. The derivative of $$\rho(\log\rho-1)$$ is $$\log\rho$$, and the framework and reservoir terms are linear in $$\rho$$. We obtain one equation for every point:

$$\log\rho(\mathbf{r})+\frac{\delta\widetilde{F}_{\mathrm{gg}}}{\delta\rho(\mathbf{r})}+v(\mathbf{r})-\mu=0$$

Solving for the density in the first term gives

$$\rho_{\mathrm{new}}(\mathbf{r})=\note{gray}{e^{\mu-v(\mathbf{r})}}{without interaction}\,\note{amber}{\exp\left[-\frac{\delta\widetilde{F}_{\mathrm{gg}}}{\delta\rho(\mathbf{r})}\right]}{gas–gas}$$

The first factor is the density in the low-pressure limit. It is fixed by the framework and the reservoir. The second factor corrects it for the other molecules. We can interpret the derivative as the free energy cost, in units of $$k_BT$$, of adding a molecule at $$\mathbf{r}$$ due to its interaction with the other molecules. This cost is high in a crowded region and can be negative when attractive interactions dominate.

However, the cost itself depends on the density, so the equation has $$\rho$$ on both sides. We solve it by repeated substitution, which is called **Picard iteration**. We evaluate the cost at the current density, compute $$\rho_{\mathrm{new}}$$, and move only a part of the way towards it:

$$\rho\leftarrow(1-\alpha)\,\rho+\alpha\,\rho_{\mathrm{new}},\qquad 0<\alpha\leq 1$$

Without this mixing, the iteration tends to overshoot. If the density is too high somewhere, the cost there is also too high, and the next density is too low. We stop when $$\rho_{\mathrm{new}}$$ and $$\rho$$ agree before mixing. The change after mixing is not a good criterion, since it is small whenever $$\alpha$$ is small.

It remains to choose the initial density. The low-pressure limit is a natural choice, but at high pressure it already fails. In the tube, it puts more than one bead into a space that fits only one, and the cost of such a density is undefined. In the following figure, we therefore cap the initial density at 0.5 beads per unit length. Since the beads are on a line, we can use the exact functional of Percus.

{% include animation.liquid path="assets/img/blog/ads_relax.webp" still="assets/img/blog/ads_relax-still.webp" alt="Left: a teal density curve in the tube moves step by step onto the purple Monte Carlo histogram. Right: the number of beads inside, which starts far too high, drops to 4 beads because of the cap, and settles on the Monte Carlo value of 4.9 after 74 steps." caption="Classical DFT in the tube, at a pressure between the medium and the high one of the earlier figures. The first frame shows the shortcut without crowding, which is far off the chart. Capping it gives the flat line at step 1, which is then corrected step by step. After 74 steps it lies on the Monte Carlo average (purple), including the dips and the ripples. Right: the number of beads inside, which is the area under the teal curve." %}

Here, each iteration updates the density function itself. After 74 iterations, the integral of the density gives 4.887 beads, compared to 4.886 obtained from a long Monte Carlo simulation. The two agree because the functional is exact. With an approximate functional, the resulting density can differ systematically from the true equilibrium density, even if the iteration converges. This distinction becomes important when using classical DFT calculations as training data.

### Two routes to one density

The tube made both methods easy to draw, but we are interested in real materials. Let us return to methane in MOF-5 and follow both methods at a pressure of 65 bar.

{% include figure.liquid loading="lazy" path="assets/img/blog/ads_routes.webp" class="img-fluid" zoomable=true alt="Top row: three snapshots of the MOF-5 cell with 93, 109 and 104 methane molecules, and an arrow labeled average that leads to a purple cloud in the pores with N equal to 101. Bottom row: a pale and even teal cloud with 60 molecules that sharpens at steps 5 and 15 and ends at step 77 as a cloud with N equal to 120. The two final clouds have the same pattern." caption="Two routes to the density of methane in MOF-5 at 65 bar. Top: Monte Carlo collects configurations, and their average is a density. Bottom: classical DFT starts from an almost even density and updates it until it stops changing. The framework is gray. A darker cloud means more molecules, with the same scale in all five clouds." %}

The top row is Monte Carlo. Each picture is one configuration, with the methane molecules in amber. The number of molecules differs from one to the next, e.g., $$n_1=93$$ and $$n_2=109$$. Averaging $$M=48{,}000$$ such configurations from a long run gives the cloud on the right and the uptake $$N=101$$. This is the histogram that grew under the beads, now in three dimensions.

The bottom row is classical DFT. There are no molecules in these pictures, only a density. It starts almost even, because we cap the initial density as we did in the tube. Within 15 steps, the density gathers at the corners of the pores, next to the metal clusters, and after 77 steps it no longer changes. Its integral is $$N=120$$.

Both rows end in the same kind of object, so we can compare them point by point. The clouds have the same pattern, but the total of classical DFT is higher. Where does this difference come from?

## Comparison of GCMC and Classical DFT

The two routes solve the same problem, so apart from small sampling and grid errors, any difference must come from the approximation of $$F_{\mathrm{gg}}$$. Let us see how large it is as we vary the pressure. I implemented both methods using the same crystal structure, interaction parameters, and temperature. For classical DFT, I used a hard-sphere functional with a mean-field approximation for the attractive interactions between methane molecules.

{% include figure.liquid loading="lazy" path="assets/img/blog/ads_isotherm.svg" class="img-fluid" zoomable=true alt="Left: methane isotherms in MOF-5. Without crowding the uptake rises almost in a straight line; classical DFT bends and reaches 131 molecules at 100 bar; Monte Carlo reaches 116. Right: the fraction of accepted insertions falls from 33 percent in a nearly empty cell to 5 percent at 116 molecules." caption="Methane in MOF-5 at 298 K. Left: the isotherm from the shortcut without crowding, from classical DFT with a simple functional, and from Monte Carlo. Right: the fraction of insertions that Monte Carlo accepts, which falls as the cell fills." %}

At 1 bar, the three methods give similar estimates since the interactions between methane molecules are negligible. As we increase the pressure, the low-pressure approximation continues to predict an almost linear increase in uptake.

You might notice that below about 40 bar, classical DFT predicts a larger uptake than the low-pressure approximation. If we only corrected for crowding, the uptake should decrease. However, the low-pressure approximation also neglects the attraction between methane molecules, which draws additional molecules into the pores. At 10 bar, the two effects nearly cancel in the Monte Carlo result. My functional overestimates the attraction, so its curve lies above the others until crowding takes over.

**Monte Carlo becomes slow.** The Monte Carlo curve includes all of these interactions, and the right panel shows what this costs. At 1 bar, where the cell is nearly empty, one insertion in three is accepted. At 100 bar it is one in twenty, because most random positions are already taken. The answer is still right, but each useful sample costs more. For larger molecules or tighter pores, almost every insertion fails, and special moves are needed. The statistical error here is below 0.2 molecules at every pressure, because methane is small and the pores of MOF-5 are wide.

**Classical DFT is biased.** Classical DFT does not insert molecules, so it has no rejected insertions. However, its uptake is too high. It finds 29% too many molecules at 35 bar and 13% too many at 100 bar. The reason is in my simple functional. It lets each molecule feel the *average* attraction of the density around it. In a small pocket that holds one molecule at most, that average includes the molecule itself, so the molecule attracts itself. The cost comes out too low, and the pocket fills too early.

Better functionals reduce this error. A common one is based on **PC-SAFT**, an equation of state for real fluids (<span id="cite-gross2001"></span>[Gross and Sadowski, 2001](#ref-gross2001); <span id="cite-sauer2017"></span>[Sauer and Gross, 2017](#ref-sauer2017)), and it has been tested against GCMC on porous materials (<span id="cite-dufour2025"></span>[Dufour-Decieux et al., 2025](#ref-dufour2025)). So the size of the error in my figure belongs to my functional, not to classical DFT in general. However, some error typically remains in three dimensions, since the exact functional is unknown.

The isotherm only compares the totals. Do the two methods at least agree on *where* the molecules are?

{% include figure.liquid loading="lazy" path="assets/img/blog/ads_slices.svg" class="img-fluid" zoomable=true alt="Six maps of methane density in MOF-5, at 1 bar and 65 bar, from the shortcut, classical DFT and Monte Carlo. At 1 bar all three look alike. At 65 bar the shortcut is much too dark, while classical DFT and Monte Carlo show the same pattern with 120 and 101 molecules." caption="The density of methane in one cell of MOF-5, averaged through the cell from front to back. Darker means more molecules. Each row has its own color scale, so we can compare the three methods within a row, but not the two pressures. The white holes are the metal clusters, where no methane fits. The number in each map is the uptake. Top: 1 bar. Bottom: 65 bar." %}

At 1 bar, all three methods predict high densities near the metal clusters. At 65 bar, the low-pressure approximation continues to increase the density at these sites. In contrast, both classical DFT and GCMC predict that additional molecules occupy other regions of the pore as these sites become saturated.

The last two maps at 65 bar show nearly the same pattern, and the correlation between the two densities is 0.995. The totals are 120 and 101. **In this example, classical DFT gets the picture right and the total wrong.** This makes classical DFT useful even when its uptake is off. In our work on [MADField](/blog/2026/madfield-adsorption/), we train a neural network to predict the density from a large number of cheap classical DFT calculations and then correct it with a smaller number of GCMC simulations.

## What the Experiment Reports

In the end, a prediction has to be compared with a measurement, and here one more detail matters. Both simulations count every molecule in the cell. This is the **absolute uptake**. An experiment usually cannot count the molecules inside the pores. A common procedure is to let a known amount of gas into a container with the sample and measure the final pressure. From this pressure, we can compute how much gas the open space would hold if the walls did not attract it. The rest of the gas must be there because of the attraction. The experiment therefore measures how much *more* gas the sample holds than the same open space would hold without any attraction. This is the **excess uptake** (<span id="cite-myers2002"></span>[Myers and Monson, 2002](#ref-myers2002)):

$$\shade{rose}{N_{\text{excess}}} = \note{purple}{N}{absolute uptake} - \note{gray}{\rho_{\text{gas}}\,V_{\text{open}}}{gas in the open space}$$

Here $$\rho_{\text{gas}}$$ is the density of the gas outside, and $$V_{\text{open}}$$ is the open volume of the cell. For MOF-5 it is 81% of the cell in our model.

{% include figure.liquid loading="lazy" path="assets/img/blog/ads_excess.svg" class="img-fluid" zoomable=true alt="Absolute and excess uptake of methane in MOF-5 against pressure. The absolute uptake keeps rising to 116 molecules at 100 bar. The excess uptake flattens at about 77 near 80 bar and then falls slightly." caption="Absolute uptake (purple) and excess uptake (rose) for methane in MOF-5, from the same Monte Carlo runs. The shaded gap is the gas that would fill the open space anyway." %}

The two curves start together and then separate. The absolute uptake keeps rising. The excess uptake is flat near 80 bar and then falls. The pore is not losing gas there. The gas outside is getting denser faster than the gas inside.

Before comparing a simulation with a measurement, we therefore have to check which of the two is reported. At 100 bar they differ by 41 molecules out of 116.

Which number should we use for storage? When we empty a tank, all the gas in the pores can leave, no matter whether it was attracted by the walls. We therefore use the absolute uptake. However, some gas remains at the pressure at which we have to refill the tank. The relevant number is the **working capacity**: the absolute uptake when the tank is full minus the absolute uptake when it counts as empty. For methane the usual pressures are 65 and 5.8 bar. For MOF-5 our isotherm gives about 85 molecules per cell, or roughly 184 cm³ of gas (at standard conditions) per cm³ of crystal.

## Summary

In this post, we considered how to compute the uptake of a gas in a porous material at a given temperature and pressure. In the low-pressure limit, we only need to evaluate the interaction between a single molecule and the adsorbent. At higher pressures, we also need to account for interactions among the adsorbate molecules.

GCMC accounts for these interactions by sampling configurations with a varying number of molecules, although inserting a molecule becomes increasingly difficult at high densities. Classical DFT rewrites the same problem as an optimization over the density, in which only the gas–gas term has to be approximated. The density obtained from either method gives us both the adsorption sites and, upon integration, the absolute uptake. When comparing with experimental measurements of excess uptake, we need to subtract the contribution of the bulk gas occupying the accessible volume.

The density is also a natural target for a machine learning model. The post on [MADField](/blog/2026/madfield-adsorption/) explains why, and how to combine the two methods for training.

## Appendix

### The arrival curve

In the balance figure, the departure rate with $$n$$ beads is $$n$$ (each bead leaves at rate 1). The arrival rate is

$$a_n = z\int \left\langle e^{-\Delta U(\mathbf{r})}\right\rangle_n d\mathbf{r}$$

where the average runs over states with $$n$$ beads, and $$\Delta U(\mathbf{r})$$ is the energy of adding a bead at $$\mathbf{r}$$. For hard beads the integral is the average free space, weighted by the attraction of the walls. Balance between neighboring counts gives $$\pi(n+1)/\pi(n) = a_n/(n+1)$$, which is how the right panel follows from the left.

### The tube

The bead centers move in $$[0,8]$$ with wall energy $$-2.5\,(e^{-x/0.6}+e^{-(8-x)/0.6})\,k_BT$$. If the reservoir is a line of the same beads with density $$b$$, its activity is $$z=\frac{b}{1-b}e^{b/(1-b)}$$. Low, medium and high pressure mean $$b=0.05$$, $$0.3$$ and $$0.6$$, and the DFT movie uses $$0.5$$. In the movie, the first density has 0.5 beads per unit length everywhere, i.e., 4 beads in total. The iteration mixes the logarithms of the two densities with $$\alpha=0.1$$, which keeps the density positive. Percus' functional in units of $$k_BT$$ is

$$F_{\mathrm{gg}}[\rho] = -\int \rho(x)\,\ln\left(1-\int_{x-1}^{x}\rho(y)\,dy\right)dx$$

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

[^mu]: The usual convention is $$z=e^{\mu/k_BT}/\Lambda^3$$, where $$\Lambda$$ is the thermal wavelength of the molecule. The factor $$\Lambda^3$$ depends only on the temperature and the mass of the molecule. We absorb it into $$\mu$$, which shifts the zero of the chemical potential and changes nothing else.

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
