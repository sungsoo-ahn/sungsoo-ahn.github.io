---
layout: post
title: "Filling a Pore: Gas Adsorption for ML Researchers"
date: 2026-05-21
last_updated: 2026-12-31
description: "How much gas fits in a pore? Grand canonical Monte Carlo and classical density functional theory, derived and drawn for methane in a real crystal, MOF-5."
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

Suppose that we are given a porous material, a gas species, a temperature, and a pressure. How much gas can we store in the material? For example, the following animation shows how the number of methane molecules inside a porous crystal changes as we increase the pressure.

{% include animation.liquid path="assets/img/blog/ads_fill.webp" still="assets/img/blog/ads_fill-still.webp" alt="Left: the open framework of the crystal MOF-5, which fills with amber methane molecules. Right: the number of methane molecules in the cell against pressure, which rises steeply at first and then bends, reaching about 116 at 100 bar." caption="Methane (amber) fills the crystal MOF-5 as the pressure outside rises from 0 to 100 bar at room temperature. The picture shows one repeating cell, 2.6 nm wide. The jagged line counts the molecules in the picture. The faint smooth line is the average over a long simulation at each pressure." %}

The crystal in this example is MOF-5 (<span id="cite-eddaoudi2002"></span>[Eddaoudi et al., 2002](#ref-eddaoudi2002)), a **metal-organic framework** (MOF) consisting of metal clusters connected by organic linkers. By varying the metal clusters and the linkers, we can construct a large number of different MOFs (<span id="cite-furukawa2013"></span>[Furukawa et al., 2013](#ref-furukawa2013)). The following figure shows four of them.

{% include figure.liquid loading="lazy" path="assets/img/blog/ads_frameworks.webp" class="img-fluid" zoomable=true alt="Four crystal structures seen along a channel: MOF-5 and HKUST-1 with square openings, Mg-MOF-74 with a hexagonal opening, and the denser UiO-66." caption="Four MOFs, drawn at the same scale from their measured crystal structures. Blue: metal atoms, pink: oxygen, gray: carbon, white: hydrogen. The labels give the metal and the diameter of the largest sphere that fits into the pores. Structures: <span id='cite-lock2010'></span><a href='#ref-lock2010'>Lock et al., 2010</a>; <span id='cite-getzschmann2010'></span><a href='#ref-getzschmann2010'>Getzschmann et al., 2010</a>; <span id='cite-queen2014'></span><a href='#ref-queen2014'>Queen et al., 2014</a>; <span id='cite-lee2018'></span><a href='#ref-lee2018'>Lee et al., 2018</a>." %}

The picture of each crystal is drawn from its CIF (crystallographic information file), the standard format in which measured crystal structures are published. It lists the shape of the repeating cell and the position of every atom. We will use the CIF of MOF-5 throughout this post, since it is also the input of a simulation.

One of the main applications of these materials is gas storage and separation, e.g., methane storage and carbon dioxide capture. For these applications, we would like to predict how much gas a given MOF can hold. The accumulation of gas molecules on a surface is called **adsorption**. We refer to the solid as the **adsorbent** and the gas being adsorbed as the **adsorbate**. The amount of gas adsorbed at a given temperature and pressure is called the **uptake**. By varying the pressure while fixing the temperature, we obtain a curve called an **isotherm**, shown on the right in the animation.

How much do we gain by introducing the adsorbent? In our simulation, a cell of MOF-5 contains approximately 75 methane molecules at 35 bar. An empty box of the same volume at the same temperature and pressure contains only about 16. Interestingly, even though the framework occupies part of the volume, we can store almost five times as many molecules.

From an ML perspective, predicting the uptake seems to be a scalar regression problem. However, the uptake is the integral of a more informative quantity, the equilibrium density field $$\rho(\mathbf{r})$$, which gives the average number of molecules per unit volume at position $$\mathbf{r}$$:

$$N=\int\rho(\mathbf{r})\,d\mathbf{r}$$

The density tells us not only how many molecules are adsorbed, but also where. In this post, I will introduce two widely used approaches for computing it. **Grand canonical Monte Carlo** (GCMC) samples configurations of the molecules and averages them, whereas **classical density functional theory** (cDFT) directly optimizes over density functions. Both approaches are used to generate training data for ML models.

Molecules in a three-dimensional crystal are hard to draw, since they hide each other. We will therefore develop both methods for methane in a flat plane through MOF-5, where we can see every molecule, and then return to the full crystal.

## How Does Pressure Affect Adsorption?

In MOF-5, the uptake increased with the pressure outside the crystal. To see why, we need to know which arrangements of the molecules are likely at a given pressure. Let us start by describing one arrangement and its energy.

{% include figure.liquid loading="lazy" path="assets/img/blog/ads_plane.webp" class="img-fluid" zoomable=true alt="Left: a horizontal plane cutting through the atoms of MOF-5, with six amber methane molecules in it. Right: the plane from above, with a large octagonal pore in the middle, blue energy map darkest at its corners, and two molecules labeled r i and r j joined by a dashed line." caption="Six methane molecules in a plane through MOF-5. Left: the plane in the crystal. Right: the same molecules from above, with the atoms on both sides of the plane drawn faintly. The blue map is the energy \(v(\mathbf{r})\) of a single molecule, in units of \(k_BT\). No molecule fits into the light gray region. The cell repeats, so a molecule that is cut at one edge continues at the opposite edge." %}

On the left, a plane cuts through the crystal. We let the methane molecules (amber) move only in this plane.[^layer] On the right, we look at the same plane from above. We describe what we see by a **configuration**

$$x=(n,\mathbf{r}_1,\dots,\mathbf{r}_n)$$

where $$n$$ is the number of molecules and $$\mathbf{r}_i$$ is the position of the $$i$$-th molecule. In the figure, $$n=6$$. The energy of a configuration has two terms:

$$U(x)=\note{amber}{\sum_{i<j}u(\mathbf{r}_i,\mathbf{r}_j)}{gas–gas}+\note{indigo}{\sum_{i}v(\mathbf{r}_i)}{framework}$$

The gas–gas term adds up the interaction $$u(\mathbf{r}_i,\mathbf{r}_j)$$ of every pair of molecules, such as the pair connected by the dashed line. Two methane molecules repel each other strongly when they overlap, and attract each other weakly when they are slightly further apart.

The framework term adds up $$v(\mathbf{r}_i)$$, the energy of a single molecule at $$\mathbf{r}_i$$ due to all atoms of the crystal. This is the blue map in the figure. We compute it from the CIF: for each position, we add up the interaction between a methane molecule and every atom, and we assume that the atoms do not move.[^ff] In the light gray region, the molecule would overlap with an atom, so $$v$$ is huge. The darkest spots are the corners next to the metal clusters, where $$v\approx-5$$. Here and below, we measure every energy in units of $$k_BT$$, so that a Boltzmann factor is simply $$e^{-U}$$.

If the pore were closed, $$n$$ would be fixed and the Boltzmann factor $$e^{-U(x)}$$ would be all we need. But the pore is open. It exchanges molecules with the gas outside, which we call the **reservoir**, and $$n$$ changes all the time. We have to account for what happens to the reservoir when it gives a molecule to the pore. The **chemical potential** $$\mu$$ is the change in the free energy of the reservoir when we add one molecule to it. Taking $$n$$ molecules out therefore changes it by $$-\mu n$$, and we add this to the energy:

$$E(x)=\note{gray}{U(x)}{molecules in the pore}-\note{green}{\mu n}{reservoir}$$

This is where the pressure enters. For a dilute gas, $$e^{\mu}$$ is simply the number of molecules per volume outside, which is proportional to the pressure.[^mu] A higher pressure means a larger $$\mu$$, and a larger $$\mu$$ lowers the energy of configurations with many molecules. The Boltzmann factor of $$E$$ gives the distribution over configurations.

> **Grand canonical distribution.** At fixed volume, temperature and chemical potential,
>
> $$\pi(x)\propto\frac{e^{-E(x)}}{n!}$$
{: .block-definition }

The $$n!$$ is there because the molecules are identical. When we integrate over the positions $$\mathbf{r}_1,\dots,\mathbf{r}_n$$, we visit each arrangement $$n!$$ times, once for every way of labeling the molecules. (<a href="/blog/2026/ensembles-thermostats-barostats/">An earlier post</a> explains where such ensembles come from.) For ML readers, this is an energy-based model over sets of variable size.

The following figure shows this distribution in our plane for three pressures.

{% include figure.liquid loading="lazy" path="assets/img/blog/ads_pressure.svg" class="img-fluid" zoomable=true alt="Three panels of the plane at 2, 10 and 65 bar with one, four and twelve methane molecules. Below each, a histogram of the number of molecules with averages 1.1, 4.4 and 12.2." caption="Methane in the plane at three pressures. Top: one configuration each, with a typical number of molecules. Bottom: the distribution of the number \(n\) of molecules. The dark bar is the number in the picture above it." %}

The top row shows one configuration for each pressure, and the bottom row shows how often each number of molecules occurs. As the pressure increases from 2 to 65 bar, $$\mu$$ increases from $$-8.6$$ to $$-5.3$$, and the distribution moves from about one molecule to about twelve. The number still fluctuates at a fixed pressure. The uptake is its average,

$$N=\mathbb{E}_{\pi}[n]$$

and the density $$\rho(\mathbf{r})$$ is the average number of molecules per volume at $$\mathbf{r}$$ under the same distribution. How can we compute these averages?

## Adsorption in the Low-Pressure Limit

The difficulty is the gas–gas term, because it couples all the molecules. Let us first see what we obtain without it. This is the low-pressure limit, where the molecules are too far apart to interact, i.e., $$u=0$$. In this case, $$E(x)=\sum_i\left(v(\mathbf{r}_i)-\mu\right)$$, and the grand canonical distribution becomes a product:

$$\pi(x) \propto \frac{1}{n!}\prod_{i=1}^n e^{\mu-v(\mathbf{r}_i)}$$

Let $$Q = \int e^{\mu-v(\mathbf{r})}\,d\mathbf{r}$$. Integrating over the positions gives $$\pi(n) \propto Q^n/n!$$, which is a Poisson distribution with mean $$Q$$. Given $$n$$, each molecule is located at $$\mathbf{r}$$ with probability density $$e^{\mu-v(\mathbf{r})}/Q$$, independently of the others. The density is the average number of molecules times this probability density, and $$Q$$ cancels:

$$\rho(\mathbf{r}) = Q\cdot\frac{e^{\mu-v(\mathbf{r})}}{Q}=e^{\mu-v(\mathbf{r})}$$

This looks like a Boltzmann distribution without its normalizing constant. The constant is missing because $$\rho$$ also determines how many molecules there are, so it should not integrate to one.

In the low-pressure limit, computing the density simply amounts to evaluating the energy of a single molecule at each position. How accurate is this as we increase the pressure? The following figure compares it with the density including the gas–gas term, which we will compute by Monte Carlo in the next section.

{% include figure.liquid loading="lazy" path="assets/img/blog/ads_alone.svg" class="img-fluid" zoomable=true alt="Density maps in the plane at 1 and 65 bar. At 1 bar the formula and Monte Carlo look the same, with 0.6 molecules each. At 65 bar the formula is much darker at the corners of the pore, with 34.3 molecules against 12.2." caption="The density in the plane without interaction (gray) and with interaction (purple). Darker means more molecules. The two maps at the same pressure share one scale. At 1 bar they agree. At 65 bar, the formula without interaction overfills the corners." %}

At 1 bar, the two densities agree, and both integrate to 0.6 molecules. At 65 bar, the formula gives 34.3 molecules, whereas the correct average is 12.2. The corners show what goes wrong. Each corner next to a metal cluster has room for one molecule. The formula puts 2.4 molecules there on average, since no molecule knows about the others.

Hence, the main difficulty is the interaction among the gas molecules, in particular the **crowding** due to their finite size. GCMC and classical DFT address it in different ways.

## Grand Canonical Monte Carlo: Count the Molecules

We know the grand canonical distribution $$\pi$$ up to a constant, so we can draw samples from it by Markov chain Monte Carlo. Since the number of molecules is also random, the proposals have to include adding and removing molecules. This is **grand canonical Monte Carlo**, or GCMC (<span id="cite-adams1975"></span>[Adams, 1975](#ref-adams1975)). Each step proposes one of three changes:

1. **Move** a molecule by a small distance.
2. **Insert** a new molecule at a random position.
3. **Delete** a randomly chosen molecule.

If we accepted every proposal, the molecules would soon overlap. To sample from $$\pi$$, we use the Metropolis-Hastings rule. If $$q(x'\mid x)$$ is the probability of proposing $$x'$$ from the current configuration $$x$$, we accept with probability

$$\min\left(1,\;\note{purple}{\frac{\pi(x')}{\pi(x)}}{target ratio}\;\note{gray}{\frac{q(x\mid x')}{q(x'\mid x)}}{proposal ratio}\right)$$

The normalizing constant of $$\pi$$ cancels in the target ratio, so we only need the energy and the $$n!$$. Let us compute both ratios for each proposal. We write $$\Delta U=U(x')-U(x)$$ for the change of energy and $$V$$ for the volume of the cell.

**Move.** The number of molecules does not change, so the target ratio is $$e^{-\Delta U}$$. Moving a molecule is as likely to be proposed as moving it back, so the proposal ratio is one.

**Insert.** The number of molecules goes from $$n$$ to $$n+1$$, so the energy $$E$$ changes by $$\Delta U-\mu$$. The target ratio is

$$\frac{\pi(x')}{\pi(x)}=\frac{n!}{(n+1)!}\,e^{-(\Delta U-\mu)}=\frac{e^{\mu}}{n+1}\,e^{-\Delta U}$$

For the proposal ratio, the insertion picks a position with probability density $$1/V$$ and gives the new molecule one of the $$n+1$$ labels at random. The deletion that undoes it has to pick this molecule among $$n+1$$. If we attempt insertions and deletions equally often, then

$$\frac{q(x\mid x')}{q(x'\mid x)}=\frac{1/(n+1)}{(1/V)\cdot 1/(n+1)}=V$$

The product of the two ratios is $$\frac{zV}{n+1}e^{-\Delta U}$$, where we write $$z=e^{\mu}$$.

**Delete.** Deleting one of $$n$$ molecules undoes an insertion into $$n-1$$ molecules. We take the inverse of the previous product with $$n$$ replaced by $$n-1$$, and obtain $$\frac{n}{zV}e^{-\Delta U}$$.

> **Acceptance rule.** With $$n$$ molecules before the proposal, accept it with probability
>
> $$\begin{aligned}
> \text{move:}\quad & \min\left(1,\; e^{-\Delta U}\right)\\
> \text{insert:}\quad & \min\left(1,\; \frac{zV}{n+1}\,e^{-\Delta U}\right)\\
> \text{delete:}\quad & \min\left(1,\; \frac{n}{zV}\,e^{-\Delta U}\right)
> \end{aligned}$$
{: .block-lemma }

The following animation runs this rule in our plane at 35 bar, and shows the numbers for each proposal.

{% include animation.liquid path="assets/img/blog/ads_moves.webp" still="assets/img/blog/ads_moves-still.webp" alt="Left: methane molecules in the plane. Rings mark proposed moves, insertions and deletions, with the acceptance number written above. Right: a histogram of the positions so far, which grows from single squares into a smooth density with dark corners." caption="Grand canonical Monte Carlo in the plane at 35 bar. Left: consecutive proposals from one chain. The number above is the second argument of the minimum in the acceptance rule. Rejected proposals turn rose. Right: the average density so far. After twelve proposals, the movie switches to a time lapse." %}

On the left, a solid ring is a proposed position, and a dashed ring is the molecule to be moved or deleted. For example, one insertion lands next to the framework, away from the other molecules. It lowers the energy by 2.8, so the number is $$0.20\times e^{2.8}=3.13$$. This is larger than one, and the insertion is accepted. Another insertion lands on top of an existing molecule. The energy is practically infinite, the number is zero, and the insertion is rejected. The factor $$0.20$$ is $$zV/(n+1)$$ for $$n=9$$. A higher pressure increases $$z$$, which makes insertions easier and deletions harder.

On the right, we count how often each small box of the plane was occupied so far. After a few steps, these are a few isolated squares. After three million steps, the counts have become the density $$\rho(\mathbf{r})$$, and its integral is the uptake. In formulas, suppose that we record $$M$$ configurations along the chain, and let $$n_m$$ be the number of molecules in the $$m$$-th one. Then

$$N=\mathbb{E}_{\pi}[n]\approx\frac{1}{M}\sum_{m=1}^{M}n_m$$

If a proposal is rejected, we have to count the current configuration once more. Otherwise, we would underestimate the probability of configurations with a high rejection rate.

Given the energy function, GCMC converges to the exact averages, no matter how strong the interaction is. For example, the plane holds $$N=9.4$$ molecules at 35 bar. This will be our reference for the second method.

## Classical DFT: Solve for the Density

GCMC follows the positions of all molecules, and then averages over them. Can we compute the equilibrium density directly, without sampling the configurations?

This is the idea behind **classical density functional theory** (<span id="cite-evans1979"></span>[Evans, 1979](#ref-evans1979)). If you have read my <a href="/blog/2026/quantum-chemistry-dft/">previous post on DFT in quantum chemistry</a>, the formulation will look quite familiar. There, the density was that of the electrons. Here, it is that of the gas molecules.

To solve for the density, we need a property that singles it out among all possible densities. The plan is to write the grand canonical distribution as the solution of an optimization problem over distributions, and then to turn it into an optimization problem over densities.

### Minimize over distributions

Consider any distribution $$\nu$$ over configurations. We look for the one that solves

$$\min_{\nu}\left\{\note{gray}{\mathbb{E}_{\nu}[E]}{average energy}-\note{gray}{S[\nu]}{entropy}\right\},\qquad S[\nu]=-\mathbb{E}_{\nu}\left[\log\left(n!\,\nu(x)\right)\right]$$

The average energy prefers configurations with a low energy. The entropy prefers to spread the probability over many configurations. The $$n!$$ appears for the same reason as before: the molecules are identical.

If you know variational inference, this looks familiar. Let $$\Xi$$ be the normalizing constant of $$\pi$$, so that $$E(x)=-\log\left(n!\,\pi(x)\right)-\log\Xi$$. Inserting this into the objective, the $$n!$$ cancels and we get

$$\mathbb{E}_{\nu}[E]-S[\nu]=\mathbb{E}_{\nu}\left[\log\frac{\nu(x)}{\pi(x)}\right]-\log\Xi=\mathrm{KL}(\nu\,\|\,\pi)-\log\Xi$$

The KL divergence is smallest when $$\nu=\pi$$. Hence, the grand canonical distribution is the solution, and the smallest value is $$-\log\Xi$$.

### Minimize over densities

So far, we have not gained anything, since a distribution over all configurations is what we wanted to avoid. However, we only need its density. Let us therefore carry out the same minimization in two rounds:

- **Inner minimization.** Fix a density $$\rho$$ and search only among the distributions that have this density.
- **Outer minimization.** Search over the density.

We write $$\nu\to\rho$$ for "$$\nu$$ has the density $$\rho$$". The result of the inner minimization depends only on $$\rho$$. It is called the **grand potential**:

$$\Omega[\rho]=\min_{\nu\to\rho}\left\{\mathbb{E}_{\nu}[E]-S[\nu]\right\}$$

This is a functional, i.e., it takes a whole density and returns one number. The outer minimization is then a problem over densities.

> **Classical DFT.** The equilibrium density is the solution of
>
> $$\min_{\rho}\,\Omega[\rho]$$
{: .block-definition }

Let us look at both minimizations in the smallest example that has them. Consider two neighboring spots in the pore, each with room for one molecule. There are only four configurations: both spots are empty, only the left one is filled, only the right one is filled, or both are filled. A distribution $$\nu$$ consists of four probabilities. The two spots are alike, so the density is one number $$\rho$$, the probability that a given spot is filled. A molecule in a spot contributes $$v-\mu=-1.5$$ to the energy, and two neighbors repel each other with $$u=2$$.

{% include animation.liquid path="assets/img/blog/ads_two_spots.webp" still="assets/img/blog/ads_two_spots-still.webp" alt="Left: four configurations of two spots with bars for their probabilities. Middle: a curve of the objective against the probability that both are filled, with a dot sliding to its minimum. Right: the minimum for each density, which traces a curve with its lowest point at 0.57." caption="The two minimizations for two neighboring spots. Left: the distribution \(\nu\), i.e., the probabilities of the four configurations. Middle: the objective at a fixed density \(\rho\). Right: its smallest value \(\Omega[\rho]\) for each density. The middle and the right plot share the vertical axis." %}

The bars on the left are the distribution $$\nu$$. At first, the density is fixed at $$\rho=0.30$$. This does not fix the distribution: we can still choose the probability that both spots are filled, as long as the other three bars change along with it. The middle plot shows the objective $$\mathbb{E}_{\nu}[E]-S[\nu]$$ for every such choice, and the amber dot slides to its lowest point. This is the inner minimization. Its result is one number, which the dashed line carries over to the plot on the right. There, it becomes the value of $$\Omega$$ at $$\rho=0.30$$.

Repeating this for other densities, we obtain the teal curve $$\Omega[\rho]$$. The outer minimization finds its lowest point at $$\rho=0.57$$. The value there is exactly $$-\log\Xi$$, and the four bars are the grand canonical probabilities. Nothing was lost by splitting the search: every distribution has some density, so the best distribution of the best density is the best distribution overall.

### Split the objective into four terms

For two spots, the inner minimization is a search over one number. For methane in a pore, it is a search over all distributions with a given density, which is as difficult as the original problem. Do we need it for every term of the energy? Let us write the energy again:

$$E(x)=\note{amber}{\sum_{i<j}u(\mathbf{r}_i,\mathbf{r}_j)}{gas–gas}+\note{indigo}{\sum_i v(\mathbf{r}_i)}{framework}-\note{green}{\mu n}{reservoir}$$

**The framework and the reservoir** do not need the search. A small box $$d\mathbf{r}$$ at $$\mathbf{r}$$ contains $$\rho(\mathbf{r})\,d\mathbf{r}$$ molecules on average, and each of them contributes $$v(\mathbf{r})$$. Adding up the boxes, we obtain

$$\mathbb{E}_{\nu}\left[\sum_i v(\mathbf{r}_i)\right]=\int v(\mathbf{r})\,\rho(\mathbf{r})\,d\mathbf{r},\qquad \mathbb{E}_{\nu}[\mu n]=\mu N$$

These two averages are the same for every $$\nu$$ with density $$\rho$$, so we can take them out of the minimum. What remains inside is the gas–gas energy and the entropy:

$$\min_{\nu\to\rho}\left\{\mathbb{E}_{\nu}\left[\sum_{i<j}u(\mathbf{r}_i,\mathbf{r}_j)\right]-S[\nu]\right\}$$

**The entropy** differs from one $$\nu$$ to the next, but we can split off a part that depends only on the density. For this, we compare $$\nu$$ with the distribution that has the same density and places the molecules independently, as in the low-pressure limit:

$$\nu_{\rho}(x)=\frac{e^{-N}}{n!}\prod_{i=1}^n\rho(\mathbf{r}_i)$$

Writing $$\log\left(n!\,\nu\right)=\log\left(\nu/\nu_\rho\right)+\log\left(n!\,\nu_\rho\right)$$ and taking the average over $$\nu$$, the negative entropy becomes

$$-S[\nu]=\mathrm{KL}(\nu\,\|\,\nu_\rho)+\mathbb{E}_{\nu}\left[\sum_i\log\rho(\mathbf{r}_i)\right]-N=\note{amber}{\mathrm{KL}(\nu\,\|\,\nu_\rho)}{depends on $\nu$}+\note{gray}{\int\rho\,(\log\rho-1)\,d\mathbf{r}}{depends only on $\rho$}$$

In the last step, we again added up the boxes, this time with $$\log\rho(\mathbf{r})$$ in place of $$v(\mathbf{r})$$. We call the integral $$F_{\mathrm{id}}[\rho]$$, where id stands for ideal gas, i.e., a gas without interaction. It also leaves the minimum.

**The gas–gas interaction** is responsible for everything that is still inside the minimum. We call it $$F_{\mathrm{gg}}[\rho]$$:

$$F_{\mathrm{gg}}[\rho]=\min_{\nu\to\rho}\left\{\note{amber}{\mathbb{E}_{\nu}\left[\sum_{i<j}u(\mathbf{r}_i,\mathbf{r}_j)\right]}{interaction energy}+\note{amber}{\mathrm{KL}(\nu\,\|\,\nu_\rho)}{distance from independent}\right\}$$

If the molecules did not interact, the best choice would be $$\nu=\nu_\rho$$, and $$F_{\mathrm{gg}}$$ would be zero. With the interaction, $$\nu_\rho$$ is a bad choice, as the following figure shows.

{% include figure.liquid loading="lazy" path="assets/img/blog/ads_sharing.svg" class="img-fluid" zoomable=true alt="Top row: three configurations with molecules placed independently, where several overlap and are marked in rose. Bottom row: three configurations from the grand canonical distribution without overlaps. Right: the density map shared by both." caption="Two distributions with the same density at 35 bar. Top: the number of molecules and their positions are drawn independently, and some of them overlap (rose). Bottom: configurations from Monte Carlo. The number of molecules varies in both rows." %}

In the top row, we drew configurations from $$\nu_\rho$$. In 87% of such draws, at least two molecules overlap, and the interaction energy is huge. In the bottom row, we drew them from the grand canonical distribution. No molecules overlap, but the positions now depend on each other, and the KL divergence is no longer zero. Averaged over many draws, both rows give the density on the right. This is the trade-off in $$F_{\mathrm{gg}}$$: avoiding overlaps costs entropy.

Putting the terms together, we arrive at

$$\Omega[\rho]=\note{gray}{F_{\mathrm{id}}[\rho]}{entropy}+\note{amber}{F_{\mathrm{gg}}[\rho]}{gas–gas}+\note{indigo}{\int v\rho\,d\mathbf{r}}{framework}-\note{green}{\mu N}{reservoir}$$

The following figure evaluates each term for the density of methane in our plane at 35 bar.

{% include figure.liquid loading="lazy" path="assets/img/blog/ads_terms.svg" class="img-fluid" zoomable=true alt="Four columns: entropy, gas-gas, framework, reservoir. The top line writes the energy of a configuration, the bottom line the grand potential. Three columns show density-like maps with values -37.3, -33.1 and 54.8. The gas-gas column is an empty dashed box with value 2.5." caption="The four terms of the grand potential, for the density in the plane at 35 bar. A map shows how much each position contributes. Darker means a larger contribution, which is negative for the entropy and the framework. The values are in units of \(k_BT\), with lengths in Å." %}

The top line is the energy of one configuration, and the bottom line is the grand potential of a density, with the same terms in the same columns. The entropy has no counterpart in the energy, hence the zero. For the entropy, the framework, and the reservoir, there is a formula for what each position contributes. The maps show these contributions, and integrating them gives the numbers at the bottom. For the gas–gas term, there is no such map, since it is defined by a search. We only know its value here because we could work backwards from the Monte Carlo simulations.[^fgg]

### Approximate the gas–gas term

The whole difficulty is now in $$F_{\mathrm{gg}}$$. Fortunately, its definition involves neither the framework nor the reservoir. Once we have a good formula for a given gas and temperature, we can use it for every material and every pressure.

For realistic molecules, no exact formula is known, and we replace $$F_{\mathrm{gg}}$$ by an approximation $$\widetilde{F}_{\mathrm{gg}}$$. This is the only approximation in classical DFT. A simple choice treats the two effects of the interaction separately:

$$\widetilde{F}_{\mathrm{gg}}[\rho]=\note{amber}{F_{\mathrm{hard}}[\rho]}{no overlaps}+\note{amber}{\frac{1}{2}\iint\rho(\mathbf{r})\,\rho(\mathbf{r}')\,u_{\mathrm{att}}(\mathbf{r}-\mathbf{r}')\,d\mathbf{r}\,d\mathbf{r}'}{average attraction}$$

The hard-sphere term $$F_{\mathrm{hard}}$$ describes spheres that cannot overlap. Accurate formulas for it are known (<span id="cite-rosenfeld1997"></span>[Rosenfeld et al., 1997](#ref-rosenfeld1997); <span id="cite-roth2010"></span>[Roth, 2010](#ref-roth2010)). They compute, for every position, which fraction of the space around it is already taken. The double integral is the attraction $$u_{\mathrm{att}}$$ between every pair of positions, weighted by the densities at both. The factor $$1/2$$ is there because each pair appears twice.

How good is this choice? For the density in the figure above, it gives 1.0 instead of 2.5. The cost of the interaction comes out too low. An important reason is that the double integral also counts the attraction of a molecule to itself. A corner that holds one molecule has no pair in it, but its density still attracts its own density. We should therefore expect too many molecules in the pore. Papers call $$F_{\mathrm{gg}}$$ the **excess free energy functional**, and finding better approximations is an active research area.

### Picard iteration

It remains to find the density that minimizes $$\widetilde{\Omega}$$, i.e., $$\Omega$$ with $$\widetilde{F}_{\mathrm{gg}}$$ in place of $$F_{\mathrm{gg}}$$. At the minimum, changing the density slightly at any point $$\mathbf{r}$$ does not change the value, i.e., the functional derivative is zero. The derivatives of the four terms, in the same order as before, are

$$\note{gray}{\log\rho(\mathbf{r})}{entropy}+\note{amber}{\frac{\delta\widetilde{F}_{\mathrm{gg}}}{\delta\rho(\mathbf{r})}}{gas–gas}+\note{indigo}{v(\mathbf{r})}{framework}-\note{green}{\mu}{reservoir}=0$$

We move everything except $$\log\rho$$ to the right-hand side and take the exponential:

$$\rho(\mathbf{r})=\note{gray}{e^{\mu-v(\mathbf{r})}}{without interaction}\;\note{amber}{\exp\left[-\frac{\delta\widetilde{F}_{\mathrm{gg}}}{\delta\rho(\mathbf{r})}\right]}{gas–gas correction}$$

The factor $$e^{\mu-v}$$ is the density in the low-pressure limit. The other factor corrects it for the interaction. The derivative in the exponent is the free energy cost of adding a molecule at $$\mathbf{r}$$ due to the molecules around it. Where the pore is crowded, the cost is high and the correction reduces the density.

However, the correction itself depends on the density, so $$\rho$$ appears on both sides. We solve the equation by repeated substitution, called **Picard iteration**. We insert the current density into the right-hand side, call the result $$\rho_{\mathrm{new}}$$, and move only a part of the way towards it:

$$\rho\leftarrow(1-\alpha)\,\rho+\alpha\,\rho_{\mathrm{new}},\qquad 0<\alpha\leq 1$$

Without this mixing, the iteration tends to overshoot. If the density is too high somewhere, the cost there is also too high, and the next density is too low. The following animation shows the iteration in our plane at 35 bar.

{% include animation.liquid path="assets/img/blog/ads_picard.webp" still="assets/img/blog/ads_picard-still.webp" alt="Top: a gray map times an amber map equals a teal map. Bottom right: the current density, which starts pale and sharpens at the corners of the pore. Bottom left: the number of molecules per step, which rises from 5.0 to 10.9, above the dashed Monte Carlo line." caption="Picard iteration for classical DFT in the plane at 35 bar. Top: \(\rho_{\mathrm{new}}\) is the product of the density without interaction and the gas–gas correction. Bottom right: the current density. Bottom left: its integral at each step, and the Monte Carlo result (dashed)." %}

The top row is the right-hand side of the equation. The gray map $$e^{\mu-v}$$ never changes. The amber map is the correction, and it is darker where it reduces the density more. Their product is $$\rho_{\mathrm{new}}$$, which is mixed into the current density at the bottom right. The current density then sets the next correction, and so on.

We start from the low-pressure density, capped so that the molecules do not overlap, which gives an almost even density with $$N=5.0$$. At first, the correction is weak, and too much density is placed in the corners. As the density there builds up, the correction next to them becomes stronger. After 62 steps, $$\rho_{\mathrm{new}}$$ equals the current density, and we stop with $$N=10.9$$. Monte Carlo gave $$9.4$$, so the total is too high, as expected from the approximate gas–gas term. More iterations would not help, since the iteration has already found the minimum of $$\widetilde{\Omega}$$.

## Comparison of GCMC and Classical DFT

The plane made it easy to draw both methods. Let us now return to the full crystal, where the molecules can move in all three dimensions, and compare the two methods for methane in MOF-5. Nothing changes in the derivations, except that $$\mathbf{r}$$ has three coordinates.

{% include figure.liquid loading="lazy" path="assets/img/blog/ads_routes.webp" class="img-fluid" zoomable=true alt="Top row: three snapshots of the MOF-5 cell with 105, 96 and 97 methane molecules, and an arrow labeled average that leads to a purple cloud in the pores with N equal to 102. Bottom row: a pale and even teal cloud with 60 molecules that sharpens at steps 5 and 15 and ends at step 78 as a cloud with N equal to 122." caption="Two routes to the density of methane in MOF-5 at 65 bar. Top: Monte Carlo collects configurations, and their average is a density. Bottom: classical DFT starts from an almost even density and updates it until it stops changing. The framework is gray. A darker cloud means more molecules, with the same scale in all five clouds." %}

The top row is Monte Carlo at 65 bar. Each picture is one configuration, and the number of molecules differs from one to the next, e.g., $$n_1=105$$ and $$n_2=96$$. Averaging $$M=48{,}000$$ such configurations gives the cloud on the right and the uptake $$N=102$$. The bottom row is classical DFT. There are no molecules in these pictures, only a density. Within 15 steps, it gathers in the corners next to the metal clusters, and after 78 steps it no longer changes. Its integral is $$N=122$$.

As in the plane, the total of classical DFT is too high. Let us see how the difference depends on the pressure.

{% include figure.liquid loading="lazy" path="assets/img/blog/ads_isotherm.svg" class="img-fluid" zoomable=true alt="Left: methane isotherms in MOF-5. Without interaction the uptake rises almost in a straight line; classical DFT bends and reaches 133 molecules at 100 bar; Monte Carlo reaches 116. Right: the fraction of accepted insertions falls from 33 percent in a nearly empty cell to 5 percent at 116 molecules." caption="Methane in MOF-5 at 298 K. Left: the isotherm without interaction, from classical DFT with our simple functional, and from Monte Carlo. Right: the fraction of insertions that Monte Carlo accepts, which falls as the cell fills." %}

At 1 bar, the three estimates agree, since the interactions between methane molecules are negligible. As we increase the pressure, the low-pressure formula continues almost linearly, whereas the other two curves bend because of crowding.

You might notice that below about 40 bar, classical DFT predicts even more molecules than the low-pressure formula. Crowding alone could only reduce the uptake. But the formula also neglects the attraction between methane molecules, which draws additional molecules into the pores. In the Monte Carlo result, the two effects nearly cancel at 10 bar. Our functional overestimates the attraction, so its curve lies above the others until crowding takes over.

**Classical DFT is biased.** It finds 30% too many molecules at 35 bar and 14% too many at 100 bar. The size of this error belongs to our simple functional, not to classical DFT in general. A common choice in the literature is based on **PC-SAFT**, an equation of state fitted to the measured properties of real fluids (<span id="cite-gross2001"></span>[Gross and Sadowski, 2001](#ref-gross2001); <span id="cite-sauer2017"></span>[Sauer and Gross, 2017](#ref-sauer2017)), and it has been tested against GCMC on porous materials (<span id="cite-dufour2025"></span>[Dufour-Decieux et al., 2025](#ref-dufour2025)). However, some error typically remains, since the exact functional is unknown.

**Monte Carlo becomes slow.** The right plot shows the fraction of insertions that are accepted. In a nearly empty cell, it is one in three. At 100 bar, it is about one in twenty, because most random positions are already taken. The answer is still right, but each useful sample costs more. For larger molecules or tighter pores, almost every insertion fails.

The isotherm only compares the totals. Do the two methods at least agree on *where* the molecules are?

{% include figure.liquid loading="lazy" path="assets/img/blog/ads_slices.svg" class="img-fluid" zoomable=true alt="Six maps of methane density in MOF-5, at 1 bar and 65 bar, without interaction, from classical DFT and from Monte Carlo. At 1 bar all three look alike. At 65 bar the map without interaction is much too dark at the corners, while classical DFT and Monte Carlo show the same pattern with 122 and 102 molecules." caption="The density of methane in one cell of MOF-5, averaged through the cell from front to back. Darker means more molecules. Each row has its own scale, so we can compare the three methods within a row, but not the two pressures. The white holes are the metal clusters, where no methane fits. The number in each map is the uptake." %}

At 1 bar, all three methods predict high densities near the metal clusters. At 65 bar, the low-pressure formula continues to increase the density at these sites. In contrast, both classical DFT and GCMC predict that these sites saturate and that additional molecules occupy other regions of the pore. Their maps at 65 bar show nearly the same pattern, and the correlation between the two densities is 0.994, although the totals are 122 and 102.

**In this example, classical DFT gets the picture right and the total wrong.** This makes classical DFT useful even when its uptake is off. In our work on [MADField](/blog/2026/madfield-adsorption/), we train a neural network to predict the density from a large number of cheap classical DFT calculations and then correct it with a smaller number of GCMC simulations.

## What the Experiment Reports

In the end, a prediction has to be compared with a measurement, and here one more detail matters. Both simulations count every molecule in the cell. This is the **absolute uptake**. An experiment usually cannot count the molecules inside the pores. A common procedure is to let a known amount of gas into a container with the sample and measure the final pressure. From this pressure, we can compute how much gas the open space would hold if the walls did not attract it. The rest of the gas must be there because of the attraction. The experiment therefore measures the **excess uptake** (<span id="cite-myers2002"></span>[Myers and Monson, 2002](#ref-myers2002)):

$$\shade{indigo}{N_{\text{excess}}} = \note{purple}{N}{absolute uptake} - \note{amber}{\rho_{\text{gas}}\,V_{\text{open}}}{gas in the open space}$$

Here $$\rho_{\text{gas}}$$ is the density of the gas outside, and $$V_{\text{open}}$$ is the open volume of the cell, which is 82% of the cell in our model of MOF-5.

{% include figure.liquid loading="lazy" path="assets/img/blog/ads_excess.svg" class="img-fluid" zoomable=true alt="Absolute and excess uptake of methane in MOF-5 against pressure. The absolute uptake keeps rising to 116 molecules at 100 bar. The excess uptake flattens at about 78 near 80 bar and then falls slightly." caption="Absolute uptake (purple) and excess uptake (blue) for methane in MOF-5, from the same Monte Carlo runs. The shaded gap is the gas that would fill the open space anyway." %}

The two curves start together and then separate. The absolute uptake keeps rising, whereas the excess uptake is flat near 80 bar and then falls. The pore is not losing gas there. The gas outside is getting denser faster than the gas inside. At 100 bar, the two numbers differ by 41 molecules out of 116, so we have to check which of the two is reported.

Which number should we use for storage? When we empty a tank, all the gas in the pores can leave, no matter whether it was attracted by the walls. We therefore use the absolute uptake. However, some gas remains at the pressure at which we have to refill the tank. The relevant number is the **working capacity**: the absolute uptake when the tank is full minus the absolute uptake when it counts as empty. For methane, the usual pressures are 65 and 5.8 bar. For MOF-5, our isotherm gives about 86 molecules per cell, or roughly 186 cm³ of gas (at standard conditions) per cm³ of crystal.

## Summary

In this post, we considered how to compute the uptake of a gas in a porous material at a given temperature and pressure. At low pressure, we only need the energy of a single molecule at each position. At higher pressures, the molecules get in each other's way, and we need the grand canonical distribution over configurations with a varying number of molecules.

GCMC samples from this distribution and averages. It is exact for a given energy function, but inserting a molecule becomes difficult in a crowded pore. Classical DFT rewrites the same problem as a minimization over the density. Three of the four terms are known, and only the gas–gas term has to be approximated.

Both methods end with a density, whose integral is the uptake. The density is therefore also a natural target for a machine learning model. The post on [MADField](/blog/2026/madfield-adsorption/) explains why, and how to combine the two methods for training.

[^layer]: The plane stands for a layer as thick as one methane molecule (3.72 Å). The energies are those of the real crystal, but the numbers of molecules in the plane are only for illustration.

[^ff]: Methane is treated as a single sphere, and all interactions have the Lennard-Jones form, with parameters for MOF-5 from <span id="cite-dubbeldam2007"></span>[Dubbeldam et al. (2007)](#ref-dubbeldam2007). The temperature is 298 K everywhere.

[^mu]: The usual convention is $$e^{\mu/k_BT}/\Lambda^3$$ for this quantity, where the factor $$\Lambda^3$$ depends only on the temperature and the mass of the molecule. We absorb it into $$\mu$$. At high pressure, the molecules outside also interact, and doubling the pressure does not exactly double $$e^{\mu}$$. Papers therefore replace the pressure by the **fugacity** $$f=k_BT\,e^{\mu}$$. For methane at 100 bar, it is about 82 bar.

[^fgg]: Since $$\pi\propto e^{-U+\mu n}/n!$$, the derivative of $$\log\Xi$$ with respect to $$\mu$$ is $$N$$. Integrating the uptake over $$\mu$$, starting from an empty pore, gives $$\Omega=-\log\Xi$$ at the equilibrium density. Subtracting the three known terms leaves $$F_{\mathrm{gg}}$$.

## References

- <span id="ref-eddaoudi2002"></span>Eddaoudi, M. et al. (2002). Systematic design of pore size and functionality in isoreticular MOFs and their application in methane storage. [Science 295, 469](https://doi.org/10.1126/science.1067208). <a href="#cite-eddaoudi2002" class="reversefootnote" role="doc-backlink">↩</a>
- <span id="ref-furukawa2013"></span>Furukawa, H., Cordova, K. E., O'Keeffe, M. & Yaghi, O. M. (2013). The chemistry and applications of metal-organic frameworks. [Science 341, 1230444](https://doi.org/10.1126/science.1230444). <a href="#cite-furukawa2013" class="reversefootnote" role="doc-backlink">↩</a>
- <span id="ref-lock2010"></span>Lock, N. et al. (2010). Elucidating negative thermal expansion in MOF-5. *The Journal of Physical Chemistry C, 114*, 16181. [DOI](https://doi.org/10.1021/jp103212z). Structure: [COD 1516287](https://www.crystallography.net/cod/1516287.html). <a href="#cite-lock2010" class="reversefootnote" role="doc-backlink">↩</a>
- <span id="ref-getzschmann2010"></span>Getzschmann, J. et al. (2010). Methane storage mechanism in the metal-organic framework Cu3(btc)2: An in situ neutron diffraction study. *Microporous and Mesoporous Materials, 136*, 50. [DOI](https://doi.org/10.1016/j.micromeso.2010.07.020). Structure: [COD 1546786](https://www.crystallography.net/cod/1546786.html). <a href="#cite-getzschmann2010" class="reversefootnote" role="doc-backlink">↩</a>
- <span id="ref-queen2014"></span>Queen, W. L. et al. (2014). Comprehensive study of carbon dioxide adsorption in the metal–organic frameworks M2(dobdc) (M = Mg, Mn, Fe, Co, Ni, Cu, Zn). *Chemical Science, 5*, 4569. [DOI](https://doi.org/10.1039/C4SC02064B). Structure: [COD 1517475](https://www.crystallography.net/cod/1517475.html), drawn without the adsorbed CO₂. <a href="#cite-queen2014" class="reversefootnote" role="doc-backlink">↩</a>
- <span id="ref-lee2018"></span>Lee, S., Bürgi, H.-B., Alshmimri, S. A. & Yaghi, O. M. (2018). Impact of disordered guest-framework interactions on the crystallography of metal-organic frameworks. *Journal of the American Chemical Society, 140*, 8958. [DOI](https://doi.org/10.1021/jacs.8b05271). Structure: [COD 4132633](https://www.crystallography.net/cod/4132633.html). <a href="#cite-lee2018" class="reversefootnote" role="doc-backlink">↩</a>
- <span id="ref-adams1975"></span>Adams, D. J. (1975). Grand canonical ensemble Monte Carlo for a Lennard-Jones fluid. *Molecular Physics, 29*(1), 307-311. [DOI](https://doi.org/10.1080/00268977500100211). <a href="#cite-adams1975" class="reversefootnote" role="doc-backlink">↩</a>
- <span id="ref-evans1979"></span>Evans, R. (1979). The nature of the liquid-vapour interface and other topics in the statistical mechanics of non-uniform, classical fluids. *Advances in Physics, 28*(2), 143-200. [DOI](https://doi.org/10.1080/00018737900101365). <a href="#cite-evans1979" class="reversefootnote" role="doc-backlink">↩</a>
- <span id="ref-gross2001"></span>Gross, J. & Sadowski, G. (2001). Perturbed-chain SAFT: An equation of state based on a perturbation theory for chain molecules. *Industrial & Engineering Chemistry Research, 40*(4), 1244-1260. [DOI](https://doi.org/10.1021/ie0003887). <a href="#cite-gross2001" class="reversefootnote" role="doc-backlink">↩</a>
- <span id="ref-sauer2017"></span>Sauer, E. & Gross, J. (2017). Classical density functional theory for liquid-fluid interfaces and confined systems. *Industrial & Engineering Chemistry Research, 56*(14), 4119-4135. [DOI](https://doi.org/10.1021/acs.iecr.6b04551). <a href="#cite-sauer2017" class="reversefootnote" role="doc-backlink">↩</a>
- <span id="ref-dufour2025"></span>Dufour-Decieux, V., Rehner, P., Schilling, J., Moubarak, E., Gross, J. & Bardow, A. (2025). Classical density functional theory as a fast and accurate method for adsorption property prediction of porous materials. *AIChE Journal, 71*(6), e18779. [DOI](https://doi.org/10.1002/aic.18779). <a href="#cite-dufour2025" class="reversefootnote" role="doc-backlink">↩</a>
- <span id="ref-myers2002"></span>Myers, A. L. & Monson, P. A. (2002). Adsorption in porous materials at high pressure: Theory and experiment. [Langmuir 18, 10261](https://doi.org/10.1021/la026399h). <a href="#cite-myers2002" class="reversefootnote" role="doc-backlink">↩</a>
- <span id="ref-dubbeldam2007"></span>Dubbeldam, D., Walton, K. S., Ellis, D. E. & Snurr, R. Q. (2007). Exceptional negative thermal expansion in isoreticular metal-organic frameworks. [Angew. Chem. Int. Ed. 46, 4496](https://doi.org/10.1002/anie.200700218). <a href="#cite-dubbeldam2007" class="reversefootnote" role="doc-backlink">↩</a>
- <span id="ref-roth2010"></span>Roth, R. (2010). Fundamental measure theory for hard-sphere mixtures: a review. *Journal of Physics: Condensed Matter, 22*(6), 063102. [DOI](https://doi.org/10.1088/0953-8984/22/6/063102). <a href="#cite-roth2010" class="reversefootnote" role="doc-backlink">↩</a>
- <span id="ref-rosenfeld1997"></span>Rosenfeld, Y., Schmidt, M., Löwen, H. & Tarazona, P. (1997). Fundamental-measure free-energy density functional for hard spheres: Dimensional crossover and freezing. [Phys. Rev. E 55, 4245](https://doi.org/10.1103/PhysRevE.55.4245). <a href="#cite-rosenfeld1997" class="reversefootnote" role="doc-backlink">↩</a>
