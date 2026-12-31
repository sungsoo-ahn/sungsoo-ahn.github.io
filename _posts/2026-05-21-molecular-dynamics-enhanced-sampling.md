---
layout: post
title: "Escaping Energy Valleys: Enhanced Sampling for ML Researchers"
date: 2026-05-21
last_updated: 2026-12-31
description: "How to sample rare molecular events: push with a bias, correct for it, choose the coordinate, and where machine learning enters."
post_type: tutorial
authors: ["Sungsoo Ahn"]
order: 1
series: stochastic-generative-models
series_title: "Stochastic Processes and Generative Models"
series_description: "A reading path from stochastic dynamics to statistical mechanics, path measures, and generative modeling."
series_order: 4
categories: [molecular-science]
tags: [molecular-dynamics, enhanced-sampling, collective-variables, free-energy]
toc:
  sidebar: left
related_posts: false
---

<p style="color: #666; font-size: 0.9em; margin-bottom: 1.5em;">
<em>Note: I wrote this post for ML researchers who meet terms like metadynamics or collective variables in papers on molecular simulation. It continues <a href="/blog/2026/ensembles-thermostats-barostats/">From Atoms to Temperature</a> and <a href="/blog/2026/path-measures-generative-models/">From Jarzynski's Equality to Diffusion Models</a>, but can be read on its own. The motivation comes partly from two projects of our group, <a href="https://openreview.net/forum?id=WQV9kB1qSU">TPS-DPS</a> and <a href="https://arxiv.org/abs/2507.07390">BioEmu-CV</a>. Corrections are welcome.</em>
</p>

## Introduction

In molecular dynamics (MD), we simulate the motion of atoms by numerically integrating their equations of motion. Given a sufficiently long trajectory, we can estimate various properties of a molecule by averaging over the configurations visited along the trajectory. How long should we run the simulation to obtain a reasonable estimate?

To illustrate the difficulty, consider a particle moving under thermal noise in the following two-dimensional potential with two local minima, A and B.

{% include animation.liquid path="assets/img/blog/md_stuck.webp" still="assets/img/blog/md_stuck-still.webp" alt="Left: a purple surface with two valleys separated by a ridge, and a rose bead that rattles in the left valley. Right: the position of the bead over time, which stays at A for about 800 time units, jumps to B, and later returns." caption="A bead on a landscape with two valleys. The simulation waits 807 time units in valley A, and then crosses the ridge in 0.23 time units. The movie is in time lapse except for the crossing, which is in slow motion. About 200 time units later the bead returns to A." %}

In this particular trajectory, the time spent waiting for the transition is approximately 3,500 times the duration of the transition itself. For a molecular system, we typically use a time step of a few femtoseconds to resolve the fast vibrations of the bonds, whereas a protein may take microseconds to milliseconds to fold. Hence, we may need on the order of a billion MD steps or more to observe a single folding event. For background on molecular simulation, see <span id="cite-frenkel2001"></span>[Frenkel and Smit (2001)](#ref-frenkel2001).

Suppose that we are interested in the relative stability of A and B. For example, A and B could correspond to the folded and unfolded states of a protein or the bound and unbound states of a ligand. Do we really need to simulate the entire waiting time to estimate this quantity?

In this post, I will introduce several **enhanced sampling** methods that address this issue by modifying the dynamics and correcting for the resulting bias. If you are familiar with importance sampling, you can think of this as designing a proposal distribution from which we can easily sample both A and B. We will compare the methods on the same toy example, where we can compute the ground truth.

## Estimating Free Energy Differences Using Molecular Dynamics

Let $$U(\mathbf{x})$$ be the potential energy of a configuration $$\mathbf{x}$$. At temperature $$T$$, configurations follow the Boltzmann distribution $$p(\mathbf{x})\propto e^{-\beta U(\mathbf{x})}$$ with $$\beta = 1/k_BT$$ (<a href="/blog/2026/ensembles-thermostats-barostats/">an earlier post</a> derives it). Our question is about the probability of being in each valley:

$$\Delta F = F_B - F_A = -k_BT\,\ln\frac{P(B)}{P(A)}$$

This is the **free energy difference**. Here $$P(A)$$ is the probability of finding the bead anywhere to the left of the ridge, $$x<0$$, and $$P(B)$$ is the probability of finding it to the right, $$x>0$$. If $$\Delta F$$ is positive, A is more stable. For our landscape the exact value is $$1.94\,k_BT$$, which means that the bead should spend about 7 times longer in A than in B.

How do we get samples from this distribution? **Molecular dynamics** moves the atoms with the forces $$\mathbf{F} = -\nabla U(\mathbf{x})$$, plus friction and random kicks that stand for the surroundings at temperature $$T$$:

$$d\mathbf{x} = \mathbf{v}\,dt, \qquad m\,d\mathbf{v} = -\nabla U(\mathbf{x})\,dt - \zeta m\mathbf{v}\,dt + \sqrt{2\zeta m k_BT}\;d\mathbf{w}$$

Here $$\mathbf{v}$$ is the velocity, $$m$$ is the mass, $$\zeta$$ is the friction rate, and $$d\mathbf{w}$$ is a Gaussian random kick with variance $$dt$$. This is called **Langevin dynamics**. The friction removes energy and the kicks put it back, and the factor $$\sqrt{2\zeta m k_BT}$$ is chosen such that the two balance at temperature $$T$$. As a result, the stationary distribution of the configurations is the Boltzmann distribution, and a long enough trajectory samples from it. Hence, we can view MD as a sampling algorithm for an energy-based model with energy function $$U$$.

Our bead does not need a velocity. When the friction is strong, the velocity is forgotten almost immediately and only the position matters. In this **overdamped** limit, and in units where the diffusion constant is 1, one step of the simulation is

$$\mathbf{x} \leftarrow \mathbf{x} - \Delta t\,\nabla\left(\beta U(\mathbf{x})\right) + \sqrt{2\Delta t}\;\boldsymbol{\epsilon}, \qquad \boldsymbol{\epsilon}\sim\mathcal{N}(0, I)$$

which is gradient descent on the energy with added noise.

The simulation answers our question by counting: compare the time spent in A with the time spent in B. For a fair count, the bead must cross the ridge many times. How often does this happen? To cross, the bead must first be found on top of the ridge, and the Boltzmann distribution makes this exponentially unlikely in the height of the ridge. The number of crossings per unit time falls in the same way:

$$\text{rate} \propto e^{-\beta\,\Delta F^{\ddagger}}$$

Here $$\Delta F^{\ddagger}$$ is the climb from the valley floor to the top of the ridge. Ours is about $$9\,k_BT$$, and $$e^{-9}\approx 10^{-4}$$. A climb that is $$2.3\,k_BT$$ higher makes the wait 10 times longer. This is the wait before a crossing starts. The crossing itself is short, as we saw in the movie.

Note that $$\Delta F$$ is determined by the equilibrium probabilities of the two regions, whereas the transition time depends strongly on the height of the barrier separating them. In particular, two states with similar free energies can have an arbitrarily long transition time.

This distinction motivates enhanced sampling. If we are only interested in equilibrium probabilities, we are free to modify the dynamics as long as we can account for the change in distribution. If we are interested in transition rates or the distribution of transition paths, we also need to account for the change in dynamics.

## Importance Sampling with a Bias Potential

The ridge makes us wait, and we are free to change the dynamics. Can we simply remove the ridge? Let us add an extra energy $$V(\mathbf{x})$$ of our own choice to the landscape. It is called the **bias**. The simulation now runs on $$U+V$$, so after it equilibrates its samples follow

$$p_V(\mathbf{x}) \propto e^{-\beta\left(U(\mathbf{x})+V(\mathbf{x})\right)}$$

Although the resulting samples follow a different distribution, we know the density ratio $$p/p_V$$ up to a normalization constant. In particular, it is proportional to $$e^{\beta V}$$. Hence, we can estimate the expectation of an observable $$O$$ using

> **Reweighting.** For samples from a simulation with a fixed bias $$V$$,
>
> $$\langle O\rangle = \frac{\left\langle O\,e^{\beta V}\right\rangle_V}{\left\langle e^{\beta V}\right\rangle_V}$$
{: .block-definition }

This is self-normalized importance sampling. The bias defines the proposal distribution, and the Boltzmann distribution is the target.

{% include animation.liquid path="assets/img/blog/md_reweight.webp" still="assets/img/blog/md_reweight-still.webp" alt="Three panels. First: a double-well profile whose barrier is removed by an amber bias. Second: the histogram of the biased samples, spread between A and B. Third: the weighted histogram, which matches the true density with a tall peak at A and a small one at B." caption="Push, then correct. Left: the original energy along \(x\) (purple) and the energy after adding the bias (amber line). The bias \(V\) is negative on the ridge, and the amber area is what it removes, so the bead slides freely between A and B. Middle: the samples pile up where the true density is tiny. Right: after weighting, the samples on the former ridge almost vanish, and the two peaks have the right sizes." %}

An interesting observation is that the samples near the barrier have very small importance weights. At the top of the ridge we have $$V=-8\,k_BT$$, and the weight $$e^{\beta V}$$ is about 0.0003. Then what is the advantage of sampling these configurations more frequently? By visiting the barrier region, the particle can make multiple transitions between A and B within a single simulation, allowing us to estimate their relative probabilities.

The bias in this example was easy to write down because we could see the ridge. In a molecule with thousands of coordinates, we face two questions:

1. **Which function of the atomic coordinates should we use to define the bias?** We call this function a collective variable.
2. **How should we construct the bias potential given this collective variable?** We will consider umbrella sampling and metadynamics as two examples.

## Collective Variables

Consider a protein consisting of 1,000 atoms. Even if we discretize each of the 3,000 coordinates into a small number of bins, it would be infeasible to assign a bias to every bin of the joint configuration space. A natural approach is to parameterize the bias as a function of a low-dimensional representation of the configuration:

$$s = \xi(\mathbf{x})$$

Such a summary is called a **collective variable** (CV). Typical choices are a distance between two groups, an angle, or the number of contacts between two parts of a protein. The bias then depends on $$\mathbf{x}$$ only through $$s$$, and we write it as $$V(s)$$.

Which bias should we choose? In the toy example we removed a ridge that we could see. To do the same with $$s$$, we need to know where the ridge is when we only look at $$s$$. This is described by the **free energy profile**:

$$F(s) = -k_BT\,\ln p(s) + \text{const}$$

Here $$p(s)$$ is the probability density of the value $$s$$, summed over all configurations that share it. Low $$F(s)$$ means that the value $$s$$ is common, and a ridge in $$F(s)$$ is a range of values that the simulation rarely visits. In our example, the CV is the horizontal position $$x$$, and the purple curves in the figures are its profile. Once we know $$F(s)$$, we can integrate $$e^{-\beta F(s)}$$ over each valley to get $$\Delta F$$.

What does a bias do to the profile? All configurations that share the value $$s$$ get the same factor $$e^{-\beta V(s)}$$, so the density of $$s$$ in the biased simulation is

$$p_V(s) \propto e^{-\beta\left(F(s)+V(s)\right)}$$

Hence, the ideal bias would be $$V(s) = -F(s)$$, which makes every value of $$s$$ equally likely. However, $$F(s)$$ is exactly what we want to compute. The two methods below get around this problem in different ways.

For now, assume that we have a good CV. We will come back to what happens when we do not.

## Umbrella Sampling: Many Small Problems

Umbrella sampling (<span id="cite-torrie1977"></span>[Torrie and Valleau, 1977](#ref-torrie1977)) does not need to know the ridge, because it never asks one simulation to cross it. Place many springs along the CV, and run a separate simulation with each spring:

$$V_k(\mathbf{x}) = \frac{\kappa}{2}\left(\xi(\mathbf{x})-s_k\right)^2$$

The spring holds simulation $$k$$ near the value $$s_k$$, even if this is the top of the ridge. Each simulation then measures a small piece of the profile. To see this, let $$p_k(s)$$ be the histogram that we observe with spring $$k$$. By the formula above, it is $$e^{-\beta(F(s)+V_k(s))}$$ divided by its normalization constant $$Z_k$$. Solving for the profile gives

$$F(s) = -k_BT\ln p_k(s) - V_k(s) + c_k, \qquad c_k = -k_BT\ln Z_k$$

Each spring has a different normalization constant, and a simulation only reveals the normalized histogram. So $$c_k$$ is unknown, and each piece can float up or down. Neighboring windows overlap, however, and in the overlap they must agree. That fixes all the constants but one, and the last one does not matter.

{% include animation.liquid path="assets/img/blog/md_umbrella.webp" still="assets/img/blog/md_umbrella-still.webp" alt="Top: a spring moves from left to right and leaves a colored histogram at each stop. Bottom: each histogram gives a short piece of curve at a random height; the pieces then slide vertically and join into the double-well profile." caption="Umbrella sampling with 15 windows. Top: the spring (amber) holds the bead near one position at a time. Bottom: each window gives one piece of the profile with an unknown height. Sliding the pieces until their overlaps agree gives the full profile." %}

In practice the histograms are noisy, so the pieces never agree exactly on their overlaps. Two standard estimators choose the heights by weighting each window according to how many samples it has at each $$s$$: WHAM (<span id="cite-kumar1992"></span>[Kumar et al., 1992](#ref-kumar1992)) and MBAR (<span id="cite-shirts2008"></span>[Shirts and Chodera, 2008](#ref-shirts2008)). The appendix gives the equations.

The windows are independent, so we can run them in parallel. The cost is planning: we must choose the centers and the stiffness in advance, and without overlap between neighbors the pieces cannot be joined.

## Metadynamics: Fill the Valleys

Metadynamics (<span id="cite-laio2002"></span>[Laio and Parrinello, 2002](#ref-laio2002)) removes this planning. It builds the bias while the simulation runs. At regular intervals, it drops a small hill of energy at the current value of the CV:

$$V_t(s) = \sum_{t_i<t} w_i\,\exp\!\left(-\frac{(s-s_i)^2}{2\sigma^2}\right)$$

Here $$s_i$$ is the CV value at the deposition time $$t_i$$, $$w_i$$ is the height of the hill, and $$\sigma$$ is its width. Places that were visited become less attractive. Picture pouring sand wherever the bead stands: the valley fills up until the bead can walk out.

{% include animation.liquid path="assets/img/blog/md_fill.webp" still="assets/img/blog/md_fill-still.webp" alt="Left: the two-valley surface seen in 3D. Amber hills raise the left valley until the bead moves over the ridge, and then raise the right valley. Right: the profile F with the bias stacked on top of it, which becomes flat." caption="Metadynamics along \(x\). Purple is the original landscape and amber is the added bias. The left valley fills first. After about 50 hills the bead walks over the ridge, and the right valley fills next. After 200 hills the surface is flat to within about \(2\,k_BT\), and the added sand is a rough upside-down copy of the profile. A longer run refines it." %}

In addition to facilitating transitions, the accumulated bias itself provides an estimate of the free energy profile. To see this, note that hills keep landing on the values visited most often, until no value is preferred. At this point $$p_V(s)\propto e^{-\beta(F(s)+V(s))}$$ is uniform, so $$F(s)+V(s)$$ is constant. Up to the fluctuations due to individual hills,

$$V(s) \approx -F(s) + \text{const}$$

With hills of constant height, the bias keeps fluctuating around this value forever. When should we stop, and which of the fluctuating estimates should we report? **Well-tempered metadynamics** (<span id="cite-barducci2008"></span>[Barducci et al., 2008](#ref-barducci2008)) answers this by shrinking the hills where much sand has already been added:

$$w_i = w_0\,\exp\!\left(-\frac{\beta V_{t_i}(s_i)}{\gamma-1}\right)$$

Here $$w_0$$ is the height of the first hill, and the **bias factor** $$\gamma > 1$$ is our choice. With a large $$\gamma$$ the hills hardly shrink, and we recover the original method.

Where does the bias settle? The sand arriving at $$s$$ per unit time is proportional to how often we visit $$s$$ times the height of the hill we drop there:

$$e^{-\beta\left(F(s)+V(s)\right)}\times e^{-\frac{\beta V(s)}{\gamma-1}} = e^{-\beta\left(F(s)+\frac{\gamma}{\gamma-1}V(s)\right)}$$

The shape of the bias stops changing when all values of $$s$$ receive the same amount, which means that the exponent is constant. Solving for $$V$$, we get

$$V(s) \to -\left(1-\frac{1}{\gamma}\right)F(s) + \text{const}$$

So the bias fills only a fraction of each valley. We used $$\gamma=10$$ in the animation, so the bias cancels 90% of the profile and the remaining ridge is about $$0.9\,k_BT$$ high, which the bead crosses easily. Since we know the fraction, we can undo it and read the profile from the final bias as $$F(s) = -\frac{\gamma}{\gamma-1}V(s)$$, up to a constant.

Are the hills necessary? If the goal is a bias that cancels the profile, we can also estimate the density $$p(s)$$ from the weighted samples during the run and compute the bias directly from it. This is the idea of OPES (<span id="cite-invernizzi2020"></span>[Invernizzi and Parrinello, 2020](#ref-invernizzi2020)), which we will meet again in the last section.

The bias gives us the profile along $$s$$, but we may want the average of another quantity from the same run. For this we need to weight the samples. The reweighting formula above is for a fixed bias, so it does not apply while the hills are still growing quickly. The usual practice is to discard the early part and use a corrected weight for the rest, given in the appendix.

### Example of alanine dipeptide

How well does this work for a molecular system? A widely used example is alanine dipeptide, a molecule consisting of 22 atoms whose conformation can be largely characterized by two dihedral angles $$\phi$$ and $$\psi$$. I simulated the molecule in implicit water at 300 K using OpenMM (<span id="cite-eastman2024"></span>[Eastman et al., 2024](#ref-eastman2024)), with and without metadynamics on $$(\phi,\psi)$$. Most of the time $$\phi$$ is negative. The question is how much probability belongs to the rare state, which we define as $$0^\circ<\phi<130^\circ$$.

{% include animation.liquid path="assets/img/blog/md_alanine.webp" still="assets/img/blog/md_alanine-still.webp" alt="Left: a ball-and-stick molecule that changes its shape. Middle: the angles visited by plain dynamics, all on the left half of the plot. Right: the angles visited by metadynamics, which cover both halves." caption="Alanine dipeptide in a simulation with real forces. The molecule on the left comes from the metadynamics run; its two rotating bonds are colored teal (\(\phi\)) and amber (\(\psi\)). Each dot is one picosecond, and the rose dot is the current one. The half with \(\phi>0\) is shaded teal, and the rare state is its part below 130°. The angles are periodic, so the dots at the far right edge continue the common state at the far left." %}

The plain run in the movie never reaches the rare state, not even in its full 6 nanoseconds. Judging from this run alone, the state does not exist. I repeated it with another random seed. That run crossed once, after 4 nanoseconds, and then stayed on the other side until the end, so it suggests that the rare state holds 34% of the probability. Both answers are wrong, in opposite directions.

Metadynamics crosses within the first 0.4 nanoseconds and then goes back and forth hundreds of times. We read the profile over $$(\phi,\psi)$$ from the bias in the second half of each run, and add up the probability inside and outside the rare state. Six independent runs agree that the rare state is $$3.6\,k_BT$$ less stable, with a spread of about 0.1. That corresponds to about 3% of the probability.

Can we also read from this run how long the molecule takes to change its state? We cannot do so directly, since the 0.4 nanoseconds depend on the hills we added. The bias tells us the relative stability of the two states. Estimating the original transition rates would require additional assumptions.

## Pulling: What the Work Tells Us

Both methods need some patience. Each umbrella window must equilibrate, and metadynamics must wait for the hills to settle. What if we do not wait at all, and drag the bead from A to B with a single moving spring? This is **steered molecular dynamics**.

Since the bead has no time to equilibrate, the samples along the way do not follow a Boltzmann distribution, and the weight $$e^{\beta V}$$ is not enough to correct them. We need to keep track of how hard we pulled. Let $$\lambda$$ be the center of the spring, with energy $$\frac{\kappa}{2}(s-\lambda)^2$$. When we move the center by $$d\lambda$$ while the bead is at $$s$$, the energy of the spring changes by $$-\kappa(s-\lambda)\,d\lambda$$. The **work** $$W$$ is the sum of these changes over the pull. It is positive while the bead lags behind the spring, and negative while the bead runs ahead of it. This is the same work as in <a href="/blog/2026/path-measures-generative-models/">the post on Jarzynski's equality</a>, where a moving bowl drags beads.

Each pull gives a different value of $$W$$. A single pull is out of equilibrium, so the work is on average larger than the free energy difference. Jarzynski's equality (<span id="cite-jarzynski1997"></span>[Jarzynski, 1997](#ref-jarzynski1997)) corrects this exactly:

$$\left\langle e^{-\beta W}\right\rangle = e^{-\beta\,\Delta F_{\text{spring}}}$$

What exactly does $$\Delta F_{\text{spring}}$$ represent? Since the spring is part of the potential, this is the free energy difference between two systems with different spring centers. To recover the free energy profile of the original system, <span id="cite-hummer2001"></span>[Hummer and Szabo (2001)](#ref-hummer2001) proposed to weight each snapshot using the work accumulated up to that time and then account for the spring potential as in umbrella sampling.

{% include figure.liquid loading="lazy" path="assets/img/blog/md_pulls.svg" class="img-fluid" zoomable=true alt="Left: histograms of the work for slow and fast pulls; the fast ones are wider and shifted to the right of the dashed line. Right: dots from slow pulls lie on the exact double-well profile." caption="Left: the work of 400 pulls from A to B. The dashed line is the exact free energy difference between the two spring positions. Fast pulls waste more work and spread more. Right: the profile recovered from the slow pulls with the method of Hummer and Szabo, on top of the exact profile." %}

Then why not pull as fast as possible? The average of $$e^{-\beta W}$$ is dominated by the rare pulls with little work. For fast pulls of a large molecule, almost no pull is of this kind, and the estimate becomes unreliable. Slower pulls, or a better force than a simple spring, make the corrections smaller.

## How Should We Choose a Collective Variable?

So far, we have assumed that we know a good CV, namely $$x$$. In practice, choosing an appropriate CV is often the most difficult part of enhanced sampling. For example, consider using $$y$$, the position along the length of each valley, as the CV in metadynamics. This may seem reasonable since the average of $$y$$ is $$-0.5$$ in A and $$0.5$$ in B.

{% include animation.liquid path="assets/img/blog/md_wrong.webp" still="assets/img/blog/md_wrong-still.webp" alt="Left: amber hills raise the surface evenly along the valley, but the ridge between the valleys remains and the bead stays in the left valley. Right: the estimated profile along y lies close to the exact profile." caption="The same method with the wrong coordinate \(y\). Sand spreads along the valley, and the ridge between A and B stays. The bead never leaves A. The estimated profile (amber) even comes close to the exact one, because most of the probability is in A. It says nothing about B." %}

Suppose we only had access to the right panel, which would typically be the case in practice. The trajectory covers the entire range of the CV and the estimated free energy profile looks reasonable. However, we can see from the left panel that the trajectory has never visited B.

Importance sampling can adjust the relative contributions of the configurations we sampled. Since we have no samples from B, reweighting alone cannot resolve this issue.

### The ideal coordinate

The coordinate $$y$$ failed because it does not tell us on which side of the ridge the bead is. What would be the perfect CV? We would like a number that says how far the transition has progressed. Start a simulation at the configuration $$\mathbf{x}$$, and ask whether it reaches B before A. The probability is called the **committor**:

$$q(\mathbf{x}) = P\left(\text{reach B before A}\,\middle\vert\,\text{start at }\mathbf{x}\right)$$

It is 0 in A, 1 in B, and $$1/2$$ at the points of no preference. It measures exactly the progress of the transition and ignores everything else.

For this definition, A and B should be small regions around the two valley floors. If we kept the split at $$x=0$$, every starting point would already be in A or B, and the committor would only take the values 0 and 1.

{% include figure.liquid loading="lazy" path="assets/img/blog/md_committor.svg" class="img-fluid" zoomable=true alt="Left: the committor on the landscape, purple around A and amber around B, with a dashed ellipse around each valley floor and a nearly vertical black line where it equals one half. Middle: at fixed x the committor is a sharp curve. Right: at fixed y it spreads over almost the whole range." caption="Left: the committor of our landscape, with the black line at \(q=1/2\). The dashed outlines are the regions A and B. Middle and right: its mean (line) and spread (band) among typical configurations that share the same \(x\), or the same \(y\)." %}

The middle panel shows that all configurations with the same $$x$$ have nearly the same committor, so $$x$$ is a good CV. In the right panel, the average committor does increase with $$y$$, but the band is wide. For example, about half of the configurations at $$y=1$$ are in valley A with $$q\approx 0$$, and the other half are in valley B with $$q\approx 1$$. The value of $$y$$ does not tell them apart.

This gives a practical test of any CV. Collect configurations that share the same value of the CV, start several short simulations from each, and compare how often they reach B. If the answers differ from one configuration to another, then the CV misses something that matters.

The test needs a CV to begin with. Can we find one with ordinary dimensionality reduction? PCA looks for directions with large variance. In our landscape the variance is 0.61 along $$y$$ and 0.43 along $$x$$, and the first principal component points mostly along $$y$$. However, inside a valley the bead forgets its value of $$y$$ within about one time unit, whereas it stays on one side of the ridge for more than a hundred time units. We need the direction that is **slow** in this sense, whether or not its variance is large.

## Comparison of the Free Energy Estimates

Let us return to the question: how much more stable is A than B? I gave every method the same amount of simulated time, 400 units, and repeated each experiment 100 times. A plain simulation needs about 1,100 units on average to leave A, so the budget is tight on purpose. Besides the methods above, I included the fixed bias that removes the ridge in the importance sampling section ("one fixed push"). It is only available here because we know the landscape.

{% include figure.liquid loading="lazy" path="assets/img/blog/md_score.svg" class="img-fluid" zoomable=true alt="Dot plot of the estimated free energy difference for six methods. Four methods cluster tightly around the exact value. Plain simulation and metadynamics along y scatter widely, and many of their runs have no estimate." caption="The same question and the same budget for every method. Each dot is one run. The number on the right counts the runs with no estimate at all, because no sample they use is in B. A few estimates of the plain and \(y\) runs lie outside the plot." %}

Four methods recover the exact value, with a typical error of 0.2 to 0.3 $$k_BT$$. The plain simulation gives no estimate in 58 of 100 runs, and most of the others are far off. Metadynamics along the wrong coordinate reaches B more often, and only 24 runs have no estimate. Why does it help at all? The bias spreads the bead over the whole valley, and the ridge is lower at its far end. At $$y=2$$ the climb from the floor of the valley at the same $$y$$ is about $$7\,k_BT$$ instead of 9. However, the bead still crosses only once or twice in a typical run, compared to more than a hundred times with $$x$$, so the estimates scatter just as widely.

In this example, the difference between using the two CVs is considerably larger than the difference among the enhanced sampling algorithms using the same CV. This observation motivates the use of ML for learning CVs.

## Applications of Machine Learning

So far, we have manually specified both the CV and the form of the bias. Which components of this procedure can we learn from data?

### Learn the coordinate

Recall that a good CV is a slow coordinate. Can we train a network to find one? Take pairs of configurations separated by a time lag, and learn the features that best predict the future from the present. Fast fluctuations are forgotten after the lag, so only slow motion survives. This idea goes back to time-lagged component analysis (<span id="cite-perez2013"></span>[Perez-Hernandez et al., 2013](#ref-perez2013)).

What does it mean to predict the future of a molecule? The motion is random, so the present configuration only determines a distribution over future ones, and we need a generative model to represent it. In BioEmu-CV (<span id="cite-park2025"></span>[Park et al., 2025](#ref-park2025)), our group uses BioEmu (<span id="cite-lewis2025"></span>[Lewis et al., 2025](#ref-lewis2025)), a pretrained generative model of protein equilibrium ensembles. We keep BioEmu frozen, and train two small parts around it. An encoder maps the present configuration to the CV, and a conditioning network feeds the CV to BioEmu, which then has to generate the configuration after the time lag. The CV must keep the slow information, because BioEmu sees nothing else of the present configuration. The learned CV goes into the classical methods of this post: OPES for free energies and steered dynamics for transition paths.

Note that this training needs trajectories that already contain the transition, which is what we were missing in the first place. For BioEmu-CV, we used publicly available long folding trajectories of small proteins, simulated by D. E. Shaw Research. Learning a CV for a system without such data remains difficult.

### Learning a bias force

What if we have neither a CV nor trajectories with a transition? We can skip the CV and learn a force on all atoms that brings the molecule from A to B. Such a force also lets us answer a question that $$\Delta F$$ does not. How does the molecule get from A to B when it does so on its own? The answer is a distribution over **transition paths**. Collecting such paths is called transition path sampling (<span id="cite-bolhuis2002"></span>[Bolhuis et al., 2002](#ref-bolhuis2002)).

The paths we generate with a learned force are not the ones the molecule would take on its own, so we need a correction again. It is now for whole paths rather than for single configurations. A path generated with an extra force has a known probability ratio to the same path without it, which is the path measure ratio from the Jarzynski post. TPS-DPS (<span id="cite-seong2024"></span>[Seong et al., 2025](#ref-seong2024)), also from our group, trains the force so that the paths it produces follow the distribution of real transition paths, without any CV.

### Generate the samples directly

So far, every method runs a simulation, whose samples are correlated in time. If we only want the probabilities of A and B, is the simulation necessary? A Boltzmann generator (<span id="cite-noe2019"></span>[Noé et al., 2019](#ref-noe2019)) removes it completely. It draws independent configurations from a generative model $$p_\theta$$ and corrects them with the weights

$$w(\mathbf{x}) = \frac{e^{-\beta U(\mathbf{x})}}{p_\theta(\mathbf{x})}$$

This is again self-normalized importance sampling, where the proposal distribution is parameterized by a neural network. As before, if the model fails to generate samples from B, we cannot estimate its probability reliably.

Similar issues arise in the other two approaches. A learned CV may fail to capture a slow degree of freedom, and a learned force may generate trajectories corresponding to only one of several possible transition mechanisms.

## Summary

In this post, we considered the problem of estimating the free energy difference between two metastable states. Even for two states with comparable equilibrium probabilities, the time required to observe a transition can make standard MD prohibitively expensive.

For a fixed bias potential $$V$$, we can recover equilibrium averages by reweighting the samples by $$e^{\beta V}$$. Umbrella sampling and metadynamics differ in how we construct the bias, while pulling requires a correction that depends on the work accumulated along a trajectory. In all three cases, the choice of the collective variable can significantly affect the estimate. We can use ML to learn the coordinate, the bias force, or the proposal distribution itself, but we still need sufficient coverage of the relevant states.

## Appendix

### The landscape and the simulations

All bead figures use one energy, in units of $$k_BT$$:

$$\beta U(x,y) = 8(x^2-1)^2 + x + (y-x/2)^2$$

To get the profile along $$x$$, we integrate the Boltzmann factor $$e^{-\beta U}$$ over $$y$$. The first two terms do not depend on $$y$$, so they come out of the integral. What remains is the integral of $$e^{-(y-x/2)^2}$$, which is $$\sqrt{\pi}$$ for every $$x$$. The profile is therefore exactly $$\beta F(x) = 8(x^2-1)^2+x$$, up to a constant. The bead follows overdamped Langevin dynamics with diffusion constant 1 and time step $$5\times10^{-4}$$. For the probabilities, "A" means $$x<0$$ and "B" means $$x>0$$. For the committor, A and B are the ellipses with half-widths 0.25 along $$x$$ and 0.6 along $$y$$, centered at $$(-1.02,-0.5)$$ and $$(0.98,0.5)$$.

Alanine dipeptide uses the Amber14 force field with OBC2 implicit solvent, Langevin dynamics at 300 K, and a time step of 4 fs with heavier hydrogen atoms. Hills of 1.2 kJ/mol and width 0.35 rad are added every picosecond, with $$\gamma=10$$. The free energy of the rare state comes from $$F=-\frac{10}{9}V$$, averaged over the bias in the second half of each run. The code is in the <a href="https://github.com/sungsoo-ahn/sungsoo-ahn.github.io/tree/main/scripts">scripts folder</a> of this site (`enhanced_sampling_model.py` and `simulate_alanine_dipeptide.py`).

### Joining umbrella windows

Let $$n_k(s)$$ be the histogram count of window $$k$$ and $$N_k$$ its number of samples. WHAM solves two equations by iterating between them:

$$p(s) = \frac{\sum_k n_k(s)}{\sum_k N_k\,e^{\beta\left(f_k - V_k(s)\right)}}, \qquad e^{-\beta f_k} = \sum_s p(s)\,e^{-\beta V_k(s)}$$

The numbers $$f_k$$ are the heights by which the pieces slide in the animation. MBAR uses the same equations without histogram bins.

### Reweighting well-tempered metadynamics

Even after its shape has settled, the bias keeps growing by the same amount everywhere. This does not change the forces, but a later sample would get a larger weight than an earlier one at the same $$s$$ for no reason. <span id="cite-tiwary2015"></span>[Tiwary and Parrinello (2015)](#ref-tiwary2015) remove this growth, so that the weight of a sample at time $$t$$ is

$$w_t = e^{\beta\left(V_t(s_t)-c(t)\right)}, \qquad e^{\beta c(t)} = \frac{\int e^{\frac{\gamma}{\gamma-1}\beta V_t(s)}\,ds}{\int e^{\frac{1}{\gamma-1}\beta V_t(s)}\,ds}$$

The bead experiments use this weight on the last two thirds of each run. An estimate exists only if one of these samples is in B.

### From pulls to a profile

Let the spring be at $$\lambda_t$$ with energy $$\frac{\kappa}{2}(s-\lambda_t)^2$$, and let $$W_t$$ be the work done up to time $$t$$, starting from equilibrium at $$\lambda_0$$. For every time $$t$$,

$$e^{-\beta F(s)} \propto e^{\frac{\beta\kappa}{2}(s-\lambda_t)^2}\left\langle \delta(s-s_t)\,e^{-\beta W_t}\right\rangle$$

with the same proportionality constant for all $$t$$. Each time slice gives a piece of the profile near $$\lambda_t$$, and the pieces are combined with the weights of umbrella sampling. The factor $$e^{-\beta W_t}$$ turns the snapshots of the driven system into equilibrium samples of the system with the spring held at $$\lambda_t$$.

## References

- <span id="ref-frenkel2001"></span>Frenkel, D. & Smit, B. (2001). *Understanding Molecular Simulation: From Algorithms to Applications*. Academic Press. <a href="#cite-frenkel2001" class="reversefootnote" role="doc-backlink">↩</a>
- <span id="ref-torrie1977"></span>Torrie, G. M. & Valleau, J. P. (1977). Nonphysical sampling distributions in Monte Carlo free-energy estimation: umbrella sampling. [J. Comput. Phys. 23, 187](https://doi.org/10.1016/0021-9991(77)90121-8). <a href="#cite-torrie1977" class="reversefootnote" role="doc-backlink">↩</a>
- <span id="ref-kumar1992"></span>Kumar, S., Rosenberg, J. M., Bouzida, D., Swendsen, R. H. & Kollman, P. A. (1992). The weighted histogram analysis method for free-energy calculations on biomolecules. I. The method. [J. Comput. Chem. 13, 1011](https://doi.org/10.1002/jcc.540130812). <a href="#cite-kumar1992" class="reversefootnote" role="doc-backlink">↩</a>
- <span id="ref-shirts2008"></span>Shirts, M. R. & Chodera, J. D. (2008). Statistically optimal analysis of samples from multiple equilibrium states. [J. Chem. Phys. 129, 124105](https://doi.org/10.1063/1.2978177). <a href="#cite-shirts2008" class="reversefootnote" role="doc-backlink">↩</a>
- <span id="ref-laio2002"></span>Laio, A. & Parrinello, M. (2002). Escaping free-energy minima. [PNAS 99, 12562](https://doi.org/10.1073/pnas.202427399). <a href="#cite-laio2002" class="reversefootnote" role="doc-backlink">↩</a>
- <span id="ref-barducci2008"></span>Barducci, A., Bussi, G. & Parrinello, M. (2008). Well-tempered metadynamics: a smoothly converging and tunable free-energy method. [Phys. Rev. Lett. 100, 020603](https://doi.org/10.1103/PhysRevLett.100.020603). <a href="#cite-barducci2008" class="reversefootnote" role="doc-backlink">↩</a>
- <span id="ref-invernizzi2020"></span>Invernizzi, M. & Parrinello, M. (2020). Rethinking metadynamics: From bias potentials to probability distributions. [J. Phys. Chem. Lett. 11, 2731](https://doi.org/10.1021/acs.jpclett.0c00497). <a href="#cite-invernizzi2020" class="reversefootnote" role="doc-backlink">↩</a>
- <span id="ref-eastman2024"></span>Eastman, P. et al. (2024). OpenMM 8: Molecular dynamics simulation with machine learning potentials. [J. Phys. Chem. B 128, 109](https://doi.org/10.1021/acs.jpcb.3c06662). <a href="#cite-eastman2024" class="reversefootnote" role="doc-backlink">↩</a>
- <span id="ref-jarzynski1997"></span>Jarzynski, C. (1997). Nonequilibrium equality for free energy differences. [Phys. Rev. Lett. 78, 2690](https://doi.org/10.1103/PhysRevLett.78.2690). <a href="#cite-jarzynski1997" class="reversefootnote" role="doc-backlink">↩</a>
- <span id="ref-hummer2001"></span>Hummer, G. & Szabo, A. (2001). Free energy reconstruction from nonequilibrium single-molecule pulling experiments. [PNAS 98, 3658](https://doi.org/10.1073/pnas.071034098). <a href="#cite-hummer2001" class="reversefootnote" role="doc-backlink">↩</a>
- <span id="ref-perez2013"></span>Perez-Hernandez, G. et al. (2013). Identification of slow molecular order parameters for Markov model construction. [J. Chem. Phys. 139, 015102](https://doi.org/10.1063/1.4811489). <a href="#cite-perez2013" class="reversefootnote" role="doc-backlink">↩</a>
- <span id="ref-park2025"></span>Park, S., Seong, K., Yang, S., Gomez-Bombarelli, R. & Ahn, S. (2025). Learning collective variables from BioEmu with time-lagged generation. [arXiv:2507.07390](https://arxiv.org/abs/2507.07390). <a href="#cite-park2025" class="reversefootnote" role="doc-backlink">↩</a>
- <span id="ref-lewis2025"></span>Lewis, S. et al. (2025). Scalable emulation of protein equilibrium ensembles with generative deep learning. [Science](https://doi.org/10.1126/science.adv9817). <a href="#cite-lewis2025" class="reversefootnote" role="doc-backlink">↩</a>
- <span id="ref-bolhuis2002"></span>Bolhuis, P. G., Chandler, D., Dellago, C. & Geissler, P. L. (2002). Transition path sampling: Throwing ropes over rough mountain passes, in the dark. [Annu. Rev. Phys. Chem. 53, 291](https://doi.org/10.1146/annurev.physchem.53.082301.113146). <a href="#cite-bolhuis2002" class="reversefootnote" role="doc-backlink">↩</a>
- <span id="ref-seong2024"></span>Seong, K., Park, S., Kim, S., Kim, W. Y. & Ahn, S. (2025). Transition Path Sampling with Improved Off-Policy Training of Diffusion Path Samplers. [ICLR 2025](https://openreview.net/forum?id=WQV9kB1qSU). <a href="#cite-seong2024" class="reversefootnote" role="doc-backlink">↩</a>
- <span id="ref-noe2019"></span>Noé, F., Olsson, S., Köhler, J. & Wu, H. (2019). Boltzmann generators: Sampling equilibrium states of many-body systems with deep learning. [Science 365, eaaw1147](https://doi.org/10.1126/science.aaw1147). <a href="#cite-noe2019" class="reversefootnote" role="doc-backlink">↩</a>
- <span id="ref-tiwary2015"></span>Tiwary, P. & Parrinello, M. (2015). A time-independent free energy estimator for metadynamics. [J. Phys. Chem. B 119, 736](https://doi.org/10.1021/jp504920s). <a href="#cite-tiwary2015" class="reversefootnote" role="doc-backlink">↩</a>

