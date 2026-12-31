---
layout: post
title: "Escaping Energy Valleys: Enhanced Sampling for ML Researchers"
date: 2026-05-21
last_updated: 2026-12-31
description: "How to sample rare molecular events: push a bead in two dimensions, correct for the push, choose a coordinate for a molecule, and where machine learning enters."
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

In molecular dynamics (MD), we simulate the motion of atoms by numerically integrating their equations of motion. Given a sufficiently long trajectory, we can estimate various properties of a molecule by averaging over the configurations visited along the trajectory. How long does the trajectory have to be? The average is only meaningful once the trajectory has visited all the states that matter, and moving from one state to another can take a very long time.

To see this, consider a particle moving under thermal noise in the following two-dimensional potential with two local minima, A and B. I will call the potential the landscape and the two minima its valleys, and draw the particle as a bead.

{% include animation.liquid path="assets/img/blog/md_stuck.webp" still="assets/img/blog/md_stuck-still.webp" alt="Left: a purple surface with two valleys separated by a ridge, and a rose bead that rattles in the left valley. Right: the position of the bead over time, which stays at A for about 800 time units, jumps to B, and later returns." caption="A bead on a landscape with two valleys. The simulation waits 807 time units in valley A, and then crosses the ridge in 0.23 time units. The movie is in time lapse except for the crossing, which is in slow motion. About 200 time units later the bead returns to A." %}

In this particular trajectory, the time spent waiting for the transition is approximately 3,500 times the duration of the transition itself. Molecules behave in the same way, on a much larger scale. We typically use a time step of a few femtoseconds to resolve the fast vibrations of the bonds, whereas a protein may take microseconds to milliseconds to fold. Hence, we may need on the order of a billion MD steps or more to observe a single folding event. For background on molecular simulation, see <span id="cite-frenkel2001"></span>[Frenkel and Smit (2001)](#ref-frenkel2001).

Suppose that we are interested in the relative stability of A and B. For example, A and B could correspond to the folded and unfolded states of a protein or the bound and unbound states of a ligand. During the wait, the simulation only revisits configurations of a state that it already knows. Do we really need to simulate all of it to estimate this quantity?

In this post, I will introduce several **enhanced sampling** methods that address this issue by modifying the dynamics and correcting for the resulting bias. If you are familiar with importance sampling, you can think of this as designing a proposal distribution from which we can easily sample both A and B. We will first develop the methods on this two-dimensional example, where we can push the bead in any direction and compute the ground truth. We then ask what has to change for a molecule, where there are too many directions to push.

## Estimating Free Energy Differences Using Molecular Dynamics

To make the question precise, let $$U(\mathbf{x})$$ be the potential energy of a configuration $$\mathbf{x}$$. At temperature $$T$$, configurations follow the Boltzmann distribution $$p(\mathbf{x})\propto e^{-\beta U(\mathbf{x})}$$ with $$\beta = 1/k_BT$$ (<a href="/blog/2026/ensembles-thermostats-barostats/">an earlier post</a> derives it). The more stable valley is the one with the higher probability, so we compare the two probabilities:

$$\Delta F = F_B - F_A = -k_BT\,\ln\frac{P(B)}{P(A)}$$

This is the **free energy difference**. Here $$P(A)$$ is the probability of finding the bead anywhere to the left of the ridge, $$x<0$$, and $$P(B)$$ is the probability of finding it to the right, $$x>0$$. If $$\Delta F$$ is positive, A is more stable.

For the bead, we can compute this number exactly, and we will use it to check every method in this post. The landscape is

$$\beta U(x,y) = \note{gray}{8(x^2-1)^2}{two valleys} + \note{gray}{x}{A deeper than B} + \note{gray}{\left(y-\frac{x}{2}\right)^2}{$y$ close to $x/2$}$$

The first term creates the two valleys near $$x=-1$$ and $$x=1$$ with a ridge between them, the second term makes A slightly deeper than B, and the third term keeps $$y$$ close to $$x/2$$. Since there are only two coordinates, we can sum $$e^{-\beta U}$$ over each side numerically. The exact value is $$\Delta F = 1.94\,k_BT$$, which means that the bead should spend about 7 times longer in A than in B.

For a molecule, there are too many configurations to sum over, so we have to estimate the probabilities from samples. **Molecular dynamics** generates these samples. It moves the atoms with the forces $$\mathbf{F} = -\nabla U(\mathbf{x})$$, plus friction and random kicks that stand for the surroundings at temperature $$T$$:

$$d\mathbf{x} = \mathbf{v}\,dt, \qquad m\,d\mathbf{v} = \note{purple}{-\nabla U(\mathbf{x})\,dt}{force} \; \note{gray}{- \zeta m\mathbf{v}\,dt}{friction} + \note{gray}{\sqrt{2\zeta m k_BT}\;d\mathbf{w}}{kicks}$$

Here $$\mathbf{v}$$ is the velocity, $$m$$ is the mass, $$\zeta$$ is the friction rate, and $$d\mathbf{w}$$ is a Gaussian random kick with variance $$dt$$. This is called **Langevin dynamics**. The friction removes energy and the kicks put it back, and the factor $$\sqrt{2\zeta m k_BT}$$ is chosen such that the two balance at temperature $$T$$. As a result, the stationary distribution of the configurations is the Boltzmann distribution, and a long enough trajectory samples from it. Hence, we can view MD as a sampling algorithm for an energy-based model with energy function $$U$$.

For the bead, we can simplify this further. When the friction is strong, the velocity is forgotten almost immediately and only the position matters. In this **overdamped** limit, and in units where the diffusion constant is 1, one step of the simulation is

$$\mathbf{x} \leftarrow \mathbf{x} - \Delta t\,\nabla\left(\beta U(\mathbf{x})\right) + \sqrt{2\Delta t}\;\boldsymbol{\epsilon}, \qquad \boldsymbol{\epsilon}\sim\mathcal{N}(0, I)$$

which is gradient descent on the energy with added noise.

In both cases, we can estimate $$\Delta F$$ from a trajectory by comparing the time spent in A with the time spent in B. For a fair comparison, the bead must cross the ridge many times. How often does this happen? To cross, the bead must first be found on top of the ridge, and the Boltzmann distribution makes this exponentially unlikely in the height of the ridge. The number of crossings per unit time falls in the same way:

$$\text{rate} \propto e^{-\beta\,\Delta F^{\ddagger}}$$

Here $$\Delta F^{\ddagger}$$ is the climb from the valley floor to the top of the ridge. Ours is about $$9\,k_BT$$, and $$e^{-9}\approx 10^{-4}$$. A climb that is $$2.3\,k_BT$$ higher makes the wait 10 times longer. This is the wait before a crossing starts. The crossing itself is short, as we saw in the movie.

Note that the height of the ridge is not part of our question. The free energy difference $$\Delta F$$ is determined by the equilibrium probabilities of the two regions, whereas the transition time depends strongly on the height of the ridge separating them. In particular, two states with similar free energies can have an arbitrarily long transition time.

This distinction motivates enhanced sampling. If we are only interested in equilibrium probabilities, we are free to modify the dynamics as long as we can account for the change in distribution. If we are interested in transition rates or the distribution of transition paths, we also need to account for the change in dynamics. We start with the equilibrium probabilities, and come back to transition paths at the end of the post.

## Importance Sampling with a Bias Potential

The ridge makes us wait, and we are free to change the dynamics. Can we simply remove the ridge? Let us add an extra energy $$V(\mathbf{x})$$ of our own choice to the landscape. It is called the **bias**. The simulation now runs on $$U+V$$, so after it equilibrates its samples follow

$$p_V(\mathbf{x}) \propto e^{-\beta\left(U(\mathbf{x})+V(\mathbf{x})\right)}$$

Although the resulting samples follow a different distribution, we know the density ratio $$p/p_V$$ up to a normalization constant. In particular, it is proportional to $$e^{\beta V}$$. Hence, we can estimate the expectation of an observable $$O$$ using

> **Reweighting.** For samples from a simulation with a fixed bias $$V$$,
>
> $$\langle O\rangle = \frac{\left\langle O\,e^{\beta V}\right\rangle_V}{\left\langle e^{\beta V}\right\rangle_V}$$
{: .block-definition }

This is self-normalized importance sampling. The bias defines the proposal distribution, and the Boltzmann distribution is the target. Let us apply it to the bead, with a bias that cancels the ridge.

{% include animation.liquid path="assets/img/blog/md_reweight.webp" still="assets/img/blog/md_reweight-still.webp" alt="Three panels. First: a double-well profile whose barrier is removed by an amber bias. Second: the histogram of the biased samples, spread between A and B. Third: the weighted histogram, which matches the true density with a tall peak at A and a small one at B." caption="Push, then correct. Left: the original energy along \(x\) (purple) and the energy after adding the bias (amber line). The bias \(V\) is negative on the ridge, and the amber area is what it removes, so the bead slides freely between A and B. Middle: the samples pile up where the true density is tiny. Right: after weighting, the samples on the former ridge almost vanish, and the two peaks have the right sizes." %}

With the ridge removed, the bead visits every position between A and B (middle), and the weights turn this broad histogram back into the two peaks of the Boltzmann distribution (right).

An interesting observation is that the samples near the ridge have very small importance weights. At the top of the ridge we have $$V=-8\,k_BT$$, and the weight $$e^{\beta V}$$ is about 0.0003. Then what is the advantage of sampling these configurations more frequently? By visiting the ridge, the bead can make multiple transitions between A and B within a single simulation, allowing us to estimate their relative probabilities. So these samples matter because they connect the two valleys, and every method in this post needs such a connection.

The bias in this example was easy to write down because we could see the ridge. In general, we do not know where it is. Suppose that we only know the two valleys, for example because we have one structure of a protein in each state. Can we still construct a useful bias?

## Steered Molecular Dynamics: Dragging the Bead

The simplest bias that we can build from a known position $$\mathbf{c}$$ is a spring that pulls the bead toward it:

$$V_{\mathbf{c}}(\mathbf{x}) = \frac{\kappa}{2}\left\|\mathbf{x}-\mathbf{c}\right\|^2$$

Here $$\kappa$$ is the stiffness of the spring. If we attach the spring to the floor of valley B, the bead moves there. However, it then stays in B, and a simulation that never leaves B says as little about $$P(B)/P(A)$$ as one that never leaves A. We need to connect the two valleys, so let us move the spring. In **steered molecular dynamics**, we start with the spring at the floor of A, let the bead equilibrate, and then move the center $$\mathbf{c}$$ in a straight line to the floor of B.

Can we correct the samples with the weight $$e^{\beta V}$$ again? The reweighting formula is for a fixed bias. Here the bias changes during the simulation, so we need a correction that knows how hard we pulled. When the center moves from $$\mathbf{c}_t$$ to $$\mathbf{c}_{t+1}$$ while the bead is at $$\mathbf{x}_t$$, the energy of the spring changes. The **work** $$W$$ is the sum of these changes over the pull:

$$W = \sum_t \left[V_{\mathbf{c}_{t+1}}(\mathbf{x}_t) - V_{\mathbf{c}_t}(\mathbf{x}_t)\right]$$

It increases while the bead lags behind the spring, and decreases while the bead runs ahead of it. This is the same work as in <a href="/blog/2026/path-measures-generative-models/">the post on Jarzynski's equality</a>, where a moving bowl drags beads. There we saw that the work of a single pull is on average larger than the free energy difference, and that Jarzynski's equality (<span id="cite-jarzynski1997"></span>[Jarzynski, 1997](#ref-jarzynski1997)) corrects this exactly:

$$\left\langle e^{-\beta W}\right\rangle = e^{-\beta\,\Delta F_{\text{spring}}}$$

This is importance sampling again, where a sample is now a whole pull and its weight is $$e^{-\beta W}$$. What exactly does $$\Delta F_{\text{spring}}$$ represent? The spring is part of the potential, so this is the free energy difference between the bead held at the floor of B and the bead held at the floor of A. In our example it is $$1.99\,k_BT$$. This is close to the $$1.94\,k_BT$$ that we are looking for, because the two valleys have the same shape and holding the bead costs about the same in both. We will get rid of the spring in the next section.

How fast should we pull? Jarzynski's equality holds for any speed, so it is tempting to pull fast and collect many pulls in the same simulated time. To see whether this works, the following movie shows 40 pulls at each of two speeds, with the landscape seen from above. A fast pull takes 0.5 time units, and a slow pull takes 8.

{% include animation.liquid path="assets/img/blog/md_steer.webp" still="assets/img/blog/md_steer-still.webp" alt="Left and middle: contour maps of the two valleys, where a spring center moves from A to B along a dashed line and drags a cloud of beads. Right: a dot for the work of every pull; the slow pulls end close to a dashed line, the fast ones are spread far to its right, and one fast pull has a huge weight." caption="Dragging the bead with a moving spring (amber circle). Left and middle: 40 fast pulls and 40 slow pulls, played at the same speed. Right: the work of each pull so far, and the exact \(\Delta F_{\text{spring}}\) (dashed). In the last frame, the area of each dot is proportional to its weight \(e^{-\beta W}\)." %}

The right panel shows how the work builds up. It grows while the spring drags the bead up to the ridge. On the way down, the bead runs ahead of the spring and returns a part of the work. The slow pulls get most of the work back and end with an average work of $$2.4\,k_BT$$. The fast pulls lag too far behind, and end with $$11.4\,k_BT$$ on average. In the last frame, a single fast pull carries 96% of the total weight. We ran 40 simulations, but the estimate depends on one of them, and it gives $$3.95\,k_BT$$ instead of 1.99.

So the weights of the fast pulls have a high variance. We could hope to average this out, since fast pulls are cheap and we can run many of them. However, the estimate also has a systematic error. The average of $$e^{-\beta W}$$ is dominated by rare pulls with little work, and most of the time we miss them. The average is then too small, and the estimated free energy difference is too large. To see this, I repeated the estimate 100 times at each speed. Every estimate uses 400 time units in total, which is enough for 800 pulls of duration 0.5, but only for 25 pulls of duration 16.

{% include figure.liquid loading="lazy" path="assets/img/blog/md_pull_error.svg" class="img-fluid" zoomable=true alt="Estimates of the free energy difference against the duration of a pull. Short pulls give estimates that are spread out and too high. Long pulls gather around the exact value. A separate column for eleven fixed springs is centered on the exact value." caption="Estimates of \(\Delta F_{\text{spring}}\) with the same total time. Each dot is one estimate, and the bars are the averages of 100 estimates. A few dots of the fastest pulls lie outside the plot. The last column, in teal, is explained in the next section." %}

With the fastest pulls, the average estimate is $$1.6\,k_BT$$ too high, even though each estimate uses 800 of them. The error shrinks as we slow down, and at a duration of 16 it is about $$0.02\,k_BT$$. In a real problem we do not know the exact value, and nothing in the estimate tells us whether the pulls were slow enough. A large molecule makes this harder, since many atoms have to follow the spring and each of them can lag behind. All of these difficulties come from moving the spring during the simulation.

## Umbrella Sampling: Placing Springs over the Ridge

What did the moving spring do for us? It carried the bead over the top of the ridge. The configurations there are called **transition states**, and a plain simulation almost never visits them. For this, however, the spring does not have to move. We can place several fixed springs on the way from A to B, including some on top of the ridge, and run one simulation with each of them. This is **umbrella sampling** (<span id="cite-torrie1977"></span>[Torrie and Valleau, 1977](#ref-torrie1977)). With springs at the positions $$\mathbf{c}_1,\dots,\mathbf{c}_K$$, the biases are

$$V_k(\mathbf{x}) = \frac{\kappa}{2}\left\|\mathbf{x}-\mathbf{c}_k\right\|^2$$

Each simulation is called a **window**. No window has to cross the ridge by itself, since the springs in the middle already put the bead on top of it. In addition, each bias is fixed, so we are back to the reweighting formula with the weight $$e^{\beta V_k}$$, and there is no work to correct for.

What is missing is the connection between the valleys, because no single window visits both A and B. How can we still compare them? Window $$k$$ samples the density $$p_k(\mathbf{x}) = e^{-\beta(U(\mathbf{x})+V_k(\mathbf{x}))}/Z_k$$. Let $$Z$$ be the normalization constant of the Boltzmann distribution. If we undo the spring, we get

$$p(\mathbf{x}) = \note{gray}{\frac{Z_k}{Z}}{unknown scale}\,\note{amber}{e^{\beta V_k(\mathbf{x})}}{undo the spring}\,\note{gray}{p_k(\mathbf{x})}{window $k$}$$

So each window measures the Boltzmann density near $$\mathbf{c}_k$$, up to the unknown scale $$Z_k/Z$$. Neighboring windows overlap, however, and in the overlap they must agree on $$p(\mathbf{x})$$. This fixes the scale of one window relative to the next, and moving from neighbor to neighbor connects A to B.

Let us first try this on the straight line from A to B, so that we can compare with the pulls. The first spring is at the floor of A and the last one is at the floor of B, so the ratio of their normalization constants is $$Z_K/Z_1=e^{-\beta\Delta F_{\text{spring}}}$$. This is the same quantity that we estimated from the work. The teal column in the previous figure shows the estimates from 11 windows, with the same total time as the pulls. Their average is $$1.99\,k_BT$$, which is exact to the digits shown. A single estimate is not more precise than one from the slowest pulls, but the systematic error is gone, since the estimate no longer depends on rare pulls with little work.

This number still includes the springs at the two ends. To obtain $$\Delta F$$ itself, we need the probability of each whole valley, and the windows on the line only see the configurations close to it. In two dimensions, we can afford to cover both valleys with a grid of springs. Joining the windows then gives $$p(\mathbf{x})$$ everywhere, and we add up the probability on each side of the ridge.

{% include animation.liquid path="assets/img/blog/md_grid.webp" still="assets/img/blog/md_grid-still.webp" alt="Left: a contour map of the two valleys with a grid of crosses; springs are switched on column by column and leave clouds of samples. Right: a patchwork of light and dark tiles, one per spring, which changes into two smooth dark valleys." caption="Umbrella sampling with \(11\times 11=121\) springs. Left: each amber circle is a fixed spring at a cross, and the dots are its samples. Right: each window gives one piece of \(p(\mathbf{x})\) with an unknown scale, here drawn at random (logarithmic color scale). Rescaling the pieces until neighbors agree gives the density of both valleys. The movie uses four times more samples than the experiments, for a smoother picture." %}

At first the right panel looks like a random patchwork, because the brightness of each tile has no meaning yet. Once the scales agree, valley A is darker than valley B, as it should be. With 400 time units for all windows together, 100 repeats give $$\Delta F = 1.94\,k_BT$$ on average, with a spread of 0.28.

How are the scales computed in practice? The samples are noisy, so the pieces never agree exactly on their overlaps. Two standard estimators choose the scales by weighting each window according to how many samples it has at each position: WHAM (<span id="cite-kumar1992"></span>[Kumar et al., 1992](#ref-kumar1992)) and MBAR (<span id="cite-shirts2008"></span>[Shirts and Chodera, 2008](#ref-shirts2008)).

The windows are independent, so we can run them in parallel. However, we must decide where to place the springs before we have seen a single sample. If they miss the transition states, or if neighboring windows do not overlap, the pieces cannot be joined. Can the simulation find out by itself where a bias is needed?

## Metadynamics: Placing the Bias Adaptively

**Metadynamics** (<span id="cite-laio2002"></span>[Laio and Parrinello, 2002](#ref-laio2002)) is the adaptive version of umbrella sampling. Instead of placing springs in advance, we run a single simulation and add to its bias wherever the bead has already been. This pushes the bead away from the valley it knows, until it goes over the ridge. At regular intervals, it drops a small hill of energy at the current position of the bead:

$$V_t(\mathbf{x}) = \sum_{t_i<t} \note{gray}{w_i}{height}\,\note{amber}{\exp\!\left(-\frac{\left\|\mathbf{x}-\mathbf{x}_i\right\|^2}{2\sigma^2}\right)}{hill at $\mathbf{x}_i$}$$

Here $$\mathbf{x}_i$$ is the position at the deposition time $$t_i$$, $$w_i$$ is the height of the hill, and $$\sigma$$ is its width. Places that were visited become less attractive. Picture pouring sand wherever the bead stands: the valley fills up until the bead can walk out.

{% include animation.liquid path="assets/img/blog/md_round.webp" still="assets/img/blog/md_round-still.webp" alt="Left: the two-valley surface seen in 3D. Round amber hills fill the left valley, the bead moves over the ridge, and the right valley fills until the surface is nearly flat. Right: the same hills from above, on a contour map." caption="Metadynamics in the plane. Purple is the original landscape and amber is the added bias. Left: the surface \(U+V\) that the bead feels. Right: the same hills from above, where each small dot marks the center of one hill." %}

The bead starts in A and first fills the whole length of this valley. After about 130 hills it walks over the ridge, and then it fills B. After 800 hills the surface is nearly flat, and the bead moves freely between the two valleys. We did not tell the method where B is, or where to put the hills.

To correct for this bias, we need to know where it settles. Hills keep landing on the positions visited most often, until no position is preferred. At this point the density $$e^{-\beta(U(\mathbf{x})+V(\mathbf{x}))}$$ is uniform, so $$U+V$$ is constant. Up to the fluctuations due to individual hills,

$$V(\mathbf{x}) \approx -U(\mathbf{x}) + \text{const}$$

With hills of constant height, the bias keeps fluctuating around this value forever. When should we stop, and which of the fluctuating biases should we use? **Well-tempered metadynamics** (<span id="cite-barducci2008"></span>[Barducci et al., 2008](#ref-barducci2008)) answers this by shrinking the hills where much sand has already been added:

$$w_i = w_0\,\exp\!\left(-\frac{\beta V_{t_i}(\mathbf{x}_i)}{\gamma-1}\right)$$

Here $$w_0$$ is the height of the first hill, and the **bias factor** $$\gamma > 1$$ is our choice. With a large $$\gamma$$ the hills hardly shrink, and we recover the original method. The movie uses $$\gamma=10$$.

Since the hills now shrink, the bias settles at a different place. The sand arriving at $$\mathbf{x}$$ per unit time is proportional to how often we visit $$\mathbf{x}$$ times the height of the hill we drop there:

$$\note{gray}{e^{-\beta\left(U(\mathbf{x})+V(\mathbf{x})\right)}}{how often we visit}\times \note{amber}{e^{-\frac{\beta V(\mathbf{x})}{\gamma-1}}}{height of the hill} = e^{-\beta\left(U(\mathbf{x})+\frac{\gamma}{\gamma-1}V(\mathbf{x})\right)}$$

The shape of the bias stops changing when all positions receive the same amount, which means that the exponent is constant. Solving for $$V$$, we get

$$V(\mathbf{x}) \to -\left(1-\frac{1}{\gamma}\right)U(\mathbf{x}) + \text{const}$$

So the bias fills only a fraction of each valley. With $$\gamma=10$$ it cancels 90% of the landscape, and the remaining ridge is about $$0.9\,k_BT$$ high, which the bead crosses easily.

With the ridge almost gone, the bead visits both valleys, and what remains is to weight the samples. The reweighting formula is for a fixed bias, so it does not apply while the hills are growing quickly, and we discard the early part of the run. Later, the shape of the bias has settled, and we are back to umbrella sampling, with a bias that the simulation has found by itself. Only the overall level of the bias still rises slowly. This does not change the forces, yet it would give later samples a larger weight for no reason. <span id="cite-tiwary2015"></span>[Tiwary and Parrinello (2015)](#ref-tiwary2015) show how to subtract this common growth from the bias before computing the weights. With 400 time units, 100 repeats give $$\Delta F = 1.94\,k_BT$$ on average, with a spread of 0.33.

In all of these methods, we put the bias directly on the two coordinates of the bead, and this was enough to solve the problem. Can we do the same for a molecule?

## Collective Variables

Consider alanine dipeptide, a small molecule that is widely used as a test case. Like the bead, it has two states: it stays close to one shape, which we call A, and only rarely changes to another shape B. We ask the same question as before, namely how likely B is compared to A. What is different is the dimension. The molecule has 22 atoms with three coordinates each, so $$\mathbf{x}$$ has 66 entries instead of 2.

Let us try to place springs on these 66 coordinates. In the plane, we used 11 springs per axis, or $$11^2=121$$ in total. The same grid would now need $$11^{66}$$ springs, which is more than $$10^{68}$$. Metadynamics has the same problem, since each hill only fills a small region around the current configuration, and the number of such regions in a valley grows just as quickly.

Can we save springs by placing them only on the straight line from A to B? For the bead, this line went over the ridge at its lowest point. For the molecule, it means that every atom moves in a straight line from its position in A to its position in B. The next movie shows the shapes on this line, which are the shapes where we would center the springs.

{% include animation.liquid path="assets/img/blog/md_straight.webp" still="assets/img/blog/md_straight-still.webp" alt="Three ball-and-stick pictures of the same molecule: shape A, a moving shape in the middle, and shape B. At the midpoint, the left end of the moving molecule is squeezed together. Right: the energy along the line rises to more than 2000 and falls back to zero." caption="Alanine dipeptide on the straight line from A to B. Dark balls are carbon, white hydrogen, blue nitrogen, and red oxygen. Right: the potential energy of the shape in the middle, relative to A. The movie pauses halfway." loading="lazy" %}

Halfway, the left end of the molecule is squeezed together. One of its bonds between a carbon and a hydrogen shrinks from 1.09 to 0.37 Å, and the energy rises to more than $$2{,}000\,k_BT$$. The molecule never takes such a shape on its own, so a spring centered there does not help it to go from A to B. The grid needs too many springs, and the straight line puts them in the wrong places. This is why simple quadratic biases on all coordinates do not work here.

What does the molecule do instead? If we compare A and B, the bonds have almost the same lengths. The difference is how the parts of the molecule are turned around two of the bonds. When a bond turns, the atoms attached to it move along arcs, and the straight line cuts through these arcs. So let us describe the shape by the two turning angles, which are called $$\phi$$ and $$\psi$$, and change only these. The other atoms adjust to the new angles.

{% include animation.liquid path="assets/img/blog/md_angles.webp" still="assets/img/blog/md_angles-still.webp" alt="Left: the molecule turns around a teal bond and an amber bond and keeps its bond lengths. Middle: a dot moves from A to B in the plane of the two angles. Right: the energy stays close to zero, far below the curve of the straight line." caption="The same change from A to B by turning two bonds. Left: the angle \(\phi\) turns the teal bond, and \(\psi\) turns the amber bond. Middle: the two angles of the molecule on the left. Right: the energy along the way (purple), compared to the straight line of the previous movie (rose)." loading="lazy" %}

Now the energy never rises by more than about $$20\,k_BT$$. The middle panel shows why this helps us. All 66 coordinates of the molecule change, but we can follow the transition as a single dot in a plane, and we already know how to place springs and hills in a plane. So instead of biasing all coordinates, we parameterize the bias as a function of a low-dimensional representation of the configuration:

$$s = \xi(\mathbf{x})$$

Such a summary is called a **collective variable** (CV). For alanine dipeptide, it is the pair of angles $$s=(\phi,\psi)$$. For a protein, typical choices are a distance between two groups, an angle, or the number of contacts between two parts. The bias then depends on $$\mathbf{x}$$ only through $$s$$, and we write it as $$V(s)$$.

In the plane, we could think of the bias as reshaping the energy $$U(\mathbf{x})$$. What does it reshape when it only depends on $$s$$? The answer is the **free energy profile**:

$$F(s) = -k_BT\,\ln p(s) + \text{const}$$

Here $$p(s)$$ is the probability density of the value $$s$$, summed over all configurations that share it. Low $$F(s)$$ means that the value $$s$$ is common, and a ridge in $$F(s)$$ is a range of values that the simulation rarely visits. Once we know $$F(s)$$, we can integrate $$e^{-\beta F(s)}$$ over each valley to get $$\Delta F$$.

All configurations that share the value $$s$$ get the same factor $$e^{-\beta V(s)}$$ from the bias, so the density of $$s$$ in the biased simulation is

$$p_V(s) \propto e^{-\beta\left(F(s)+V(s)\right)}$$

This is the formula for $$p_V(\mathbf{x})$$ with $$F(s)$$ in place of $$U(\mathbf{x})$$. Hence, we can reuse the methods from the plane by replacing $$\mathbf{x}$$ with $$s$$ and $$U$$ with $$F$$. There is one important difference. We knew $$U(\mathbf{x})$$ from the start, but we do not know $$F(s)$$, because it involves a sum over all configurations with the same $$s$$. The ideal bias would be $$V(s)=-F(s)$$, which makes every value of $$s$$ equally likely, and $$F(s)$$ is exactly what we want to compute.

For now, assume that we have a good CV. We will come back to what happens when we do not.

## Enhanced Sampling Along a Collective Variable

Let us first redo the bead with a CV, so that we can compare with the previous sections. We take $$s=x$$, the horizontal position, and leave $$y$$ alone. In our landscape, summing over $$y$$ gives the same factor for every $$x$$, so the exact profile is $$\beta F(x) = 8(x^2-1)^2 + x$$ up to a constant. After that, we turn to alanine dipeptide.

### Umbrella sampling and steered molecular dynamics

The springs of umbrella sampling now act on the CV:

$$V_k(\mathbf{x}) = \frac{\kappa}{2}\left(\xi(\mathbf{x})-s_k\right)^2$$

Such a spring holds the value of $$s$$ near $$s_k$$, while everything else in $$\mathbf{x}$$ is free to move. For a molecule, this means that we can hold an angle without squeezing any bond. Let $$p_k(s)$$ be the histogram that we observe in window $$k$$. As before, we undo the spring, and taking the logarithm gives a piece of the profile:

$$F(s) = \note{gray}{-k_BT\ln p_k(s)}{histogram} \; \note{amber}{- V_k(s)}{undo the spring} + \note{gray}{c_k}{unknown height}, \qquad c_k = -k_BT\ln Z_k$$

The unknown scale of each window has turned into an unknown height $$c_k$$, so each piece can float up or down. The overlaps fix all the heights but one, and the last one does not matter.

{% include animation.liquid path="assets/img/blog/md_umbrella.webp" still="assets/img/blog/md_umbrella-still.webp" alt="Top: a spring moves from left to right and leaves a colored histogram at each stop. Bottom: each histogram gives a short piece of curve at a random height; the pieces then slide vertically and join into the double-well profile." caption="Umbrella sampling along \(x\) with 15 windows. Top: the spring (amber) holds the bead near one value of \(x\) at a time. Bottom: each window gives one piece of the profile with an unknown height. Sliding the pieces until their overlaps agree gives the full profile." loading="lazy" %}

The 121 springs of the plane have become 15 windows along a line. The number of windows now depends on the dimension of $$s$$, and no longer on the number of atoms.

We can also drag this spring from A to B, as in steered molecular dynamics. Each pull again has the weight $$e^{-\beta W}$$, and fast pulls have the same problem as before. However, the work of a whole pull only gives the difference between the two ends. To obtain the profile in between, <span id="cite-hummer2001"></span>[Hummer and Szabo (2001)](#ref-hummer2001) proposed to weight each snapshot using the work accumulated up to that time, and then account for the spring as in umbrella sampling. The next figure applies this to 400 slow pulls of the bead. The dots follow the exact profile from one valley to the other, including the ridge.

{% include figure.liquid loading="lazy" path="assets/img/blog/md_pull_profile.svg" class="img-fluid" zoomable=true alt="A double-well curve with a deeper left valley at A and a shallower right valley at B. Teal dots lie on the curve." caption="The profile of the bead along \(x\). The line is the exact \(F(x)\), and the dots are recovered from pulls of duration 40 with the method of Hummer and Szabo." %}

### Metadynamics

For metadynamics, we drop the hills at the current value of the CV:

$$V_t(s) = \sum_{t_i<t} w_i\,\exp\!\left(-\frac{(s-s_i)^2}{2\sigma^2}\right)$$

Here $$s_i$$ is the value of the CV at time $$t_i$$. A hill now raises every configuration that shares this value, no matter what the other coordinates are. In our landscape, each hill becomes a long wall along $$y$$.

{% include animation.liquid path="assets/img/blog/md_fill.webp" still="assets/img/blog/md_fill-still.webp" alt="Left: the two-valley surface seen in 3D. Amber hills raise the left valley until the bead moves over the ridge, and then raise the right valley. Right: the profile F with the bias stacked on top of it, which becomes flat." caption="Metadynamics along \(x\). Purple is the original landscape and amber is the added bias. The left valley fills first. After about 50 hills the bead walks over the ridge, and the right valley fills next. After 200 hills the surface is flat to within about \(2\,k_BT\), and the added sand is a rough upside-down copy of the profile. A longer run refines it." loading="lazy" %}

The bead leaves A after about 50 hills, compared to about 130 round hills in the plane, even though the round hills were taller. The whole valley rises at once, and we do not have to fill it piece by piece.

The bias also tells us something new. By the same argument as in the plane, the bias of well-tempered metadynamics settles at

$$V(s) \to -\left(1-\frac{1}{\gamma}\right)F(s) + \text{const}$$

In the plane, this returned the energy $$U$$ that we already knew. Now it returns the unknown profile. Since we know the fraction, we can undo it and read the profile from the final bias as $$F(s) = -\frac{\gamma}{\gamma-1}V(s)$$, up to a constant.

Seen this way, the hills are only one way to build a bias that cancels the profile. We can also estimate the density $$p(s)$$ from the weighted samples during the run and compute the bias directly from it. This is the idea of OPES (<span id="cite-invernizzi2020"></span>[Invernizzi and Parrinello, 2020](#ref-invernizzi2020)), which we will meet again in the last section.

### Example of alanine dipeptide

We can now return to the molecule with 66 coordinates. I simulated alanine dipeptide in implicit water at 300 K using OpenMM (<span id="cite-eastman2024"></span>[Eastman et al., 2024](#ref-eastman2024)), with and without metadynamics on $$s=(\phi,\psi)$$. Most of the time $$\phi$$ is negative, as in shape A. The question is how much probability belongs to the rare state around shape B, which we define as $$0^\circ<\phi<130^\circ$$.

{% include animation.liquid path="assets/img/blog/md_alanine.webp" still="assets/img/blog/md_alanine-still.webp" alt="Left: a ball-and-stick molecule that changes its shape. Middle: the angles visited by plain dynamics, all on the left half of the plot. Right: the angles visited by metadynamics, which cover both halves." caption="Alanine dipeptide in a simulation with real forces. The molecule on the left comes from the metadynamics run; its two rotating bonds are colored teal (\(\phi\)) and amber (\(\psi\)). Each dot is one picosecond, and the rose dot is the current one. The half with \(\phi>0\) is shaded teal, and the rare state is its part below 130°. The angles are periodic, so the dots at the far right edge continue the common state at the far left." loading="lazy" %}

The plain run in the movie never reaches the rare state, not even in its full 6 nanoseconds. Judging from this run alone, the state does not exist. I repeated it with another random seed. That run crossed once, after 4 nanoseconds, and then stayed on the other side until the end, so it suggests that the rare state holds 34% of the probability. Both answers are wrong, in opposite directions.

Metadynamics crosses within the first 0.4 nanoseconds and then goes back and forth hundreds of times. We read the profile over $$(\phi,\psi)$$ from the bias in the second half of each run, and add up the probability inside and outside the rare state. Six independent runs agree that the rare state is $$3.6\,k_BT$$ less stable, with a spread of about 0.1. That corresponds to about 3% of the probability.

Metadynamics also crossed much earlier than the plain runs. Can we read from it how long the molecule takes to change its state? We cannot do so directly, since the 0.4 nanoseconds depend on the hills we added. The bias tells us the relative stability of the two states. Estimating the original transition rates would require additional assumptions.

## How Should We Choose a Collective Variable?

So far, we have assumed that we know a good CV, namely $$x$$ for the bead and the two angles for alanine dipeptide. In practice, choosing an appropriate CV is often the most difficult part of enhanced sampling. To see what can go wrong, consider the bead again, and use $$y$$, the position along the length of each valley, as the CV in metadynamics. This may seem reasonable since the average of $$y$$ is $$-0.5$$ in A and $$0.5$$ in B.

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

The test needs a CV to begin with. Can we find one with ordinary dimensionality reduction? PCA looks for directions with large variance. In our landscape the variance is 0.61 along $$y$$ and 0.43 along $$x$$, and the first principal component points mostly along $$y$$. However, inside a valley the bead forgets its value of $$y$$ within about one time unit, whereas it stays on one side of the ridge for more than a hundred time units. We need the direction that is **slow** in this sense, whether or not its variance is large. We will use this idea to learn a CV. Before that, let us check how much the choice of the CV matters compared to the choice of the method.

## Comparison of the Free Energy Estimates

We now have several methods and two CVs for the same bead, so we can compare them on our original question: how much more stable is A than B? I gave every method the same amount of simulated time, 400 units, and repeated each experiment 100 times. A plain simulation needs about 1,100 units on average to leave A, so the budget is tight on purpose. The figure groups the methods by what the bias acts on: both coordinates, the CV $$x$$, or the CV $$y$$. I also included the fixed bias that removes the ridge in the importance sampling section ("one fixed push"), which is umbrella sampling with a single bias. It is only available here because we know the landscape.

{% include figure.liquid loading="lazy" path="assets/img/blog/md_score.svg" class="img-fluid" zoomable=true alt="Dot plot of the estimated free energy difference for eight methods. Six methods cluster tightly around the exact value. Plain simulation and metadynamics along y scatter widely, and many of their runs have no estimate." caption="The same question and the same budget for every method. Each dot is one run. The number on the right counts the runs with no estimate at all, because no sample they use is in B. A few estimates of the plain and \(y\) runs lie outside the plot." %}

Six methods recover the exact value, with a typical error of 0.2 to 0.3 $$k_BT$$. The two methods that act on both coordinates are among them, so in two dimensions we do not need a CV. We need it because these two do not extend to a molecule. The plain simulation gives no estimate in 58 of 100 runs, and most of the others are far off. Metadynamics along the wrong coordinate reaches B more often, and only 24 runs have no estimate. Why does it help at all? The bias spreads the bead over the whole valley, and the ridge is lower at its far end. At $$y=2$$ the climb from the floor of the valley at the same $$y$$ is about $$7\,k_BT$$ instead of 9. However, the bead still crosses only once or twice in a typical run, compared to more than a hundred times with $$x$$, so the estimates scatter just as widely.

In this example, the difference between using the two CVs is considerably larger than the difference among the enhanced sampling algorithms using the same CV. This observation motivates the use of ML for learning CVs.

## Applications of Machine Learning

So far, we have manually specified both the CV and the form of the bias. Which components of this procedure can we learn from data?

### Learn the coordinate

Recall that a good CV is a slow coordinate. Can we train a network to find one? Take pairs of configurations separated by a time lag, and learn the features that best predict the future from the present. Fast fluctuations are forgotten after the lag, so only slow motion survives. This idea goes back to time-lagged component analysis (<span id="cite-perez2013"></span>[Perez-Hernandez et al., 2013](#ref-perez2013)).

What does it mean to predict the future of a molecule? The motion is random, so the present configuration only determines a distribution over future ones, and we need a generative model to represent it. In BioEmu-CV (<span id="cite-park2025"></span>[Park et al., 2025](#ref-park2025)), our group uses BioEmu (<span id="cite-lewis2025"></span>[Lewis et al., 2025](#ref-lewis2025)), a pretrained generative model of protein equilibrium ensembles. We keep BioEmu frozen, and train two small parts around it. An encoder maps the present configuration to the CV, and a conditioning network feeds the CV to BioEmu, which then has to generate the configuration after the time lag. The CV must keep the slow information, because BioEmu sees nothing else of the present configuration. The learned CV goes into the classical methods of this post: OPES for free energies and steered dynamics for transition paths.

Note that this training needs trajectories that already contain the transition, which is what we were missing in the first place. For BioEmu-CV, we used publicly available long folding trajectories of small proteins, simulated by D. E. Shaw Research. Learning a CV for a system without such data remains difficult.

### Learning a bias force

What if we have neither a CV nor trajectories with a transition? We can skip the CV and learn a force on all atoms that brings the molecule from A to B. With such a force, we can also return to the question that we set aside at the beginning. How does the molecule get from A to B when it does so on its own? The answer is a distribution over **transition paths**, which $$\Delta F$$ does not tell us. Collecting such paths is called transition path sampling (<span id="cite-bolhuis2002"></span>[Bolhuis et al., 2002](#ref-bolhuis2002)).

The paths we generate with a learned force are not the ones the molecule would take on its own, so we need a correction again. It is now for whole paths rather than for single configurations. A path generated with an extra force has a known probability ratio to the same path without it, which is the path measure ratio from the Jarzynski post. TPS-DPS (<span id="cite-seong2024"></span>[Seong et al., 2025](#ref-seong2024)), also from our group, trains the force so that the paths it produces follow the distribution of real transition paths, without any CV.

### Generate the samples directly

So far, every method runs a simulation, whose samples are correlated in time. If we only want the probabilities of A and B, is the simulation necessary? A Boltzmann generator (<span id="cite-noe2019"></span>[Noé et al., 2019](#ref-noe2019)) removes it completely. It draws independent configurations from a generative model $$p_\theta$$ and corrects them with the weights

$$w(\mathbf{x}) = \frac{\noteup{purple}{e^{-\beta U(\mathbf{x})}}{Boltzmann distribution}}{\note{gray}{p_\theta(\mathbf{x})}{model}}$$

This is again self-normalized importance sampling, where the proposal distribution is parameterized by a neural network. As before, if the model fails to generate samples from B, we cannot estimate its probability reliably.

Similar issues arise in the other two approaches. A learned CV may fail to capture a slow degree of freedom, and a learned force may generate trajectories corresponding to only one of several possible transition mechanisms.

## Summary

In this post, we considered the problem of estimating the free energy difference between two metastable states. Even for two states with comparable equilibrium probabilities, the time required to observe a transition can make standard MD prohibitively expensive.

For a fixed bias potential $$V$$, we can recover equilibrium averages by reweighting the samples by $$e^{\beta V}$$. If we drag the system with a moving spring, the correction depends on the work, and fast pulls give weights with a high variance. Umbrella sampling instead places fixed springs from one state to the other, including the transition states, and metadynamics is its adaptive version, which builds the bias from the samples during the simulation. In two dimensions, all of them can act directly on the coordinates. For a molecule, they need a collective variable, and its choice can affect the estimate more than the choice of the method. We can use ML to learn the coordinate, the bias force, or the proposal distribution itself, but we still need sufficient coverage of the relevant states.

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

