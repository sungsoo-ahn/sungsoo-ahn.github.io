---
layout: post
title: "The Fokker-Planck Equation"
date: 2026-02-04
last_updated: 2026-12-26
description: "How a noisy process for one particle becomes an equation for the whole density, and how that equation yields the probability-flow ODE and the reverse-time SDE."
post_type: tutorial
selected: true
authors: ["Sungsoo Ahn"]
order: 2
series: stochastic-generative-models
series_title: "Stochastic Processes and Generative Models"
series_description: "How a noisy process for one particle becomes an equation for the whole density, and how that equation yields the probability-flow ODE and the reverse-time SDE."
series_order: 1
categories: [generative-modeling]
tags: [fokker-planck, stochastic-differential-equations, diffusion-models]
toc:
  sidebar: left
related_posts: false
---

<p style="color: #666; font-size: 0.9em; margin-bottom: 1.5em;">
<em>Note: This post is based on material I previously studied with <a href="https://scholar.google.com/citations?user=YS0xOOMAAAAJ&hl=ko">Minkyu Kim</a>. The main text uses only multivariate calculus and probability. An appendix gives the derivation with Itô calculus.</em>
</p>

## Introduction

A diffusion model adds noise to one sample at a time. What we want to control, though, is a distribution: the data distribution at one end, a Gaussian at the other, and everything in between. If each particle follows a stochastic differential equation (SDE), how does the density of all particles move?

The Fokker-Planck equation answers this question. It also does practical work. Two results behind score-based generative modeling (<span id="cite-song2021"></span>[Song et al., 2021](#ref-song2021)) follow from it in a few lines: the probability-flow ODE, which samples without noise, and the reverse-time SDE, which turns noise back into data. This post derives the equation, checks it on an example we can solve exactly, and then derives both results.

## From Paths to Densities

Consider a process in $$\mathbb{R}^D$$ that starts from a random point and is pushed by a drift and by noise:

> **SDE.** For $$t \in [0,T]$$ and $$\mathbf{x}(0) \sim p_0$$,
>
> $$d\mathbf{x}(t) = \mathbf{f}(\mathbf{x}(t), t)\,dt + g(t)\,d\mathbf{w}(t)$$
>
> The drift $$\mathbf{f}: \mathbb{R}^D \times [0,T] \to \mathbb{R}^D$$ is a velocity, the diffusion coefficient $$g: [0,T] \to \mathbb{R}$$ sets the noise strength, and $$\mathbf{w}(t)$$ is a $$D$$-dimensional Brownian motion.
{: .block-definition }

Over a short time $$\Delta t$$, the particle takes the approximate (Euler-Maruyama) step

$$\mathbf{x}_{t+\Delta t} = \mathbf{x}_t + \mathbf{f}(\mathbf{x}_t, t)\,\Delta t + g(t)\sqrt{\Delta t}\;\mathbf{z}, \qquad \mathbf{z} \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$$

The drift moves the particle by an amount proportional to $$\Delta t$$, while the typical kick is proportional to $$\sqrt{\Delta t}$$. This difference in scale will explain the form of the equation.

Each path is random, but the density $$p_t(\mathbf{x})$$ of $$\mathbf{x}(t)$$ is not. It evolves deterministically:

{% include animation.liquid path="assets/img/blog/fp_paths_movie.webp" still="assets/img/blog/fp_paths_movie-still.webp" alt="Three-dimensional view in which a density curve sweeps forward in time while rough sample paths grow on the floor behind it. Two separate peaks at time zero merge into one bell curve." caption="Paths and density for the same SDE. Each thread on the floor is one random path, colored by the mode it starts in. The moving curve is the exact density \(p_t(x)\), which leaves a copy behind at four times. Paths are unpredictable one by one, but the density evolves smoothly from two peaks to a single bell curve." %}

> **Fokker-Planck equation.** The density of $$\mathbf{x}(t)$$ satisfies
>
> $$\frac{\partial p_t(\mathbf{x})}{\partial t} = \underbrace{-\nabla \cdot \bigl[\mathbf{f}(\mathbf{x},t)\,p_t(\mathbf{x})\bigr]}_{\text{transport by drift}} + \underbrace{\frac{g^2(t)}{2}\,\Delta p_t(\mathbf{x})}_{\text{spreading by noise}}$$
>
> where $$\nabla \cdot$$ is the divergence and $$\Delta = \sum_{i=1}^{D} \partial^2/\partial x_i^2$$ is the Laplacian, both in $$\mathbf{x}$$.
{: .block-lemma }

We assume that $$g$$ depends only on time, as in standard diffusion models. If it also depends on $$\mathbf{x}$$, then $$g^2$$ moves inside the Laplacian: the second term becomes $$\frac{1}{2}\Delta\bigl[g^2(\mathbf{x},t)\,p_t(\mathbf{x})\bigr]$$.

## Building Intuition for the Fokker-Planck Equation

The equation can look intimidating at first: a divergence, a Laplacian, and a factor of $$\frac{1}{2}$$ that seems to come from nowhere. The idea behind it is much simpler. Picture a large crowd of particles, each one drifting and jittering on its own. If we want to know how crowded a place will be a moment from now, we only need to count who walks in and who walks out.

The whole equation follows from this count. We will build it up one question at a time: how does flow change the density, how much flow do the drift and the noise each create, and why does the noise end up as a second derivative? One dimension and a few pictures are enough for most of it. The careful derivation comes in the next section.

### Probability is conserved

Particles move, but they are never created or destroyed. The probability inside a small region can therefore change only through what crosses its boundary. Let $$\mathbf{J}_t(\mathbf{x})$$ be the probability flux, the net probability crossing a unit area per unit time. In one dimension, the density in a short interval changes by inflow minus outflow:

$$\frac{\partial p_t}{\partial t} \approx \frac{J_t(x) - J_t(x+\Delta x)}{\Delta x} \;\longrightarrow\; -\frac{\partial J_t}{\partial x}$$

{% include figure.liquid loading="eager" path="assets/img/blog/fp_flux_slab.svg" alt="A two-peaked density with an interval marked by dashed lines. A long arrow enters from the left, a short arrow leaves on the right, and the density inside the interval is slightly higher a moment later." class="img-fluid rounded" zoomable=true caption="Probability is conserved across an interval. More flows in at \(x\) than flows out at \(x+\Delta x\), so probability accumulates and the density inside rises. The blue curve is the exact density a short time later. Arrow lengths are proportional to the flux." %}

In $$D$$ dimensions, this becomes the **continuity equation** $$\partial_t p_t = -\nabla \cdot \mathbf{J}_t$$. It holds for any motion that conserves probability. What makes the Fokker-Planck equation specific is the flux itself, so we need to know how much probability the drift and the noise each carry.

### Where the flux comes from

Stand at a point $$x$$ on the line and count the particles that cross it during a short time $$\Delta t$$. Movement to the right counts as positive.

**Drift: everyone moves together.** The drift shifts every nearby particle by $$f\,\Delta t$$. If $$f > 0$$, the particles that cross $$x$$ are exactly those within a distance $$f\,\Delta t$$ to its left. That strip holds probability $$p_t(x)\,f\,\Delta t$$. Dividing by $$\Delta t$$ gives the drift flux:

$$J_{\text{drift}} = f\,p_t$$

More particles cross when they move faster or when they are packed more densely.

**Noise: half go each way.** Simplify the noise to a kick of fixed size $$\sigma = g\sqrt{\Delta t}$$, to the left or right with equal chance. Now particles cross in both directions. Those within $$\sigma$$ to the left of $$x$$ cross if they are kicked right, which half of them are. Those within $$\sigma$$ to the right cross if they are kicked left, again half of them. The strips have the same width, but their average densities are about $$p_t(x - \frac{\sigma}{2})$$ and $$p_t(x + \frac{\sigma}{2})$$. The net crossing is the difference:

$$\frac{\sigma}{2}\,p_t\Bigl(x - \frac{\sigma}{2}\Bigr) - \frac{\sigma}{2}\,p_t\Bigl(x + \frac{\sigma}{2}\Bigr) \approx -\frac{\sigma^2}{2}\,\frac{\partial p_t}{\partial x}$$

Substituting $$\sigma^2 = g^2\,\Delta t$$ and dividing by $$\Delta t$$ gives the diffusion flux:

$$J_{\text{diffusion}} = -\frac{g^2}{2}\,\frac{\partial p_t}{\partial x}$$

{% include figure.liquid loading="eager" path="assets/img/blog/fp_crossing.svg" alt="Two panels of particles under a density that decreases to the right, with a vertical line at x. Left: all particles move right and the six in a thin strip cross the line. Right: particles move left or right in equal numbers; seven cross to the right and three cross to the left." class="img-fluid rounded" zoomable=true caption="Counting the particles that cross \(x\). Colored particles cross; gray ones do not. Arrows show direction only. (a) Drift moves every particle by \(f\Delta t\), so the whole strip of that width crosses. (b) Noise moves each particle by \(\sigma\), left or right. Half of each strip crosses, but the left strip holds more particles, so seven cross to the right and three to the left. The net flow is to the right, toward lower density." %}

No particle knows where the density is low. Each one is as likely to move left as right, and probability still flows downhill, only because more particles start on the crowded side. Where the density is flat, the two crossings cancel and the diffusion flux is zero, even though every particle keeps moving.

The factor $$\frac{1}{2}$$ appears because only half of each strip moves toward $$x$$. The factor $$g^2$$ appears because the kick size enters twice: larger kicks reach particles from farther away, and they also compare densities that are farther apart. Each of these contributes $$g\sqrt{\Delta t}$$, so their product is proportional to $$\Delta t$$, the same order as the drift.

The same count works along each coordinate. Adding the two fluxes and inserting them into the continuity equation gives

$$\frac{\partial p_t}{\partial t} = -\nabla \cdot \mathbf{J}_t, \qquad \mathbf{J}_t = \underbrace{\mathbf{f}\,p_t}_{\text{drift flux}} \; \underbrace{-\,\frac{g^2}{2}\,\nabla p_t}_{\text{diffusion flux}}$$

This is the Fokker-Planck equation, because the divergence of the gradient $$\nabla p_t$$ is the Laplacian $$\Delta p_t$$.

### From slope to curvature

The diffusion flux depends on the slope of the density, a first derivative. The Fokker-Planck equation contains the Laplacian, a second derivative. The step between them is conservation. A flux only carries probability through an interval. The density inside changes when the flux at one end differs from the flux at the other.

- **A constant slope cancels.** Probability flows downhill, but it leaves as fast as it arrives. The density stays the same.
- **Curvature survives.** At a peak, the density slopes down on both sides, so probability flows out on both sides and the density falls. In a valley, it flows in from both sides and the density rises.

We can check this with the count above. Take an interval of width $$\sigma$$ centered at $$x$$. The net crossing is $$\frac{\sigma}{2}\,[p_t(x-\sigma) - p_t(x)]$$ at the left end and $$\frac{\sigma}{2}\,[p_t(x) - p_t(x+\sigma)]$$ at the right end. Inflow minus outflow, divided by the width $$\sigma$$, is

$$\underbrace{\frac{p_t(x-\sigma) + p_t(x+\sigma)}{2}}_{\text{average of neighbors}} - \;p_t(x) \;\approx\; \frac{\sigma^2}{2}\,\frac{\partial^2 p_t}{\partial x^2}$$

This gives a second way to read the diffusion term. Noise moves the density at each point toward the average of its neighbors. On a straight slope, that average equals the value in the middle, so nothing changes. At a peak it is lower, and in a valley it is higher.

{% include figure.liquid loading="eager" path="assets/img/blog/fp_curvature.svg" alt="Three densities with an interval marked around x. On a straight slope, equal arrows enter and leave. At a peak, arrows leave on both sides and the center moves down to the average of its neighbors. In a valley, arrows enter from both sides and the center moves up." class="img-fluid rounded" zoomable=true caption="Slope moves probability; curvature accumulates it. Teal arrows show the diffusion flux at the two ends of the shaded interval. The dotted line joins the neighbors at \(x \pm \sigma\), and its midpoint is their average. (a) On a straight slope, inflow equals outflow, and the average matches the density at \(x\). (b) At a peak, both arrows point out, and the average is lower. (c) In a valley, both arrows point in, and the average is higher." %}

### The two fluxes together

In the plane, we can see how the two fluxes combine:

{% include figure.liquid loading="eager" path="assets/img/blog/fp_probability_flux.svg" alt="Three square panels showing a planar density with three clusters. Drift arrows point toward the center, diffusion arrows point outward from each cluster, and their sum moves probability from the clusters into the space between them." class="img-fluid rounded" zoomable=true caption="The two fluxes and their sum in the plane, for \(\mathbf{f} = -\mathbf{x}\) and \(g = \sqrt{2}\), shortly after starting from three Gaussian clusters. Purple shading and contours show the density. Drift carries probability toward the origin, and diffusion carries it down the slope, away from each peak. On the outer side of a cluster they oppose each other; on the inner side they add up. In the last panel, the density falls (red) where the total flux diverges and rises (blue) where it converges. Arrow lengths share one scale. The red and blue scales are set separately so that both are visible." %}

Letting time run shows where this leads. Below is the same planar density drawn as a surface, with the exact rate of change as its color:

{% include animation.liquid path="assets/img/blog/fp_density_surface.webp" still="assets/img/blog/fp_density_surface-still.webp" alt="A surface with three sharp peaks. The peaks are colored rose and sink while the blue region around and between them rises, until the surface becomes a single smooth hill." caption="The planar density from the previous figure over time. Height is \(p_t(\mathbf{x})\), and dark lines join points of equal height. Color shows the exact \(\partial_t p_t\): rose where the density falls, blue where it rises, and lavender where it barely changes. The peaks drain into the space between them. As the density approaches equilibrium, the two fluxes cancel and the color fades." %}

The two fluxes can balance. If $$g$$ is constant and $$\mathbf{f} = -\nabla U$$ for a potential $$U$$, then $$\mathbf{J} = \mathbf{0}$$ for $$p \propto \exp(-2U/g^2)$$, whenever this can be normalized. This is the Boltzmann distribution, discussed further in the post on [ensembles and thermostats](/blog/2026/ensembles-thermostats-barostats/).

## Deriving the Equation

Counting crossings gave the right equation, but it used a fixed kick size and treated drift and noise separately. We now repeat the argument with the actual Gaussian kicks in $$D$$ dimensions, and track the density itself instead of the flux. The derivation follows the discretization argument of <span id="cite-lai2025"></span>[Lai et al., 2025](#ref-lai2025). It is heuristic: we assume that $$\mathbf{f}$$ and $$p_t$$ are smooth and that expansions can be integrated term by term.

Split one Euler-Maruyama step into a drift move followed by a noise move:

$$\begin{aligned} \mathbf{u} &= \mathbf{y} + \mathbf{f}(\mathbf{y}, t)\,\Delta t \\ \mathbf{x} &= \mathbf{u} + \boldsymbol{\epsilon}, \qquad \boldsymbol{\epsilon} \sim \mathcal{N}(\mathbf{0},\, g^2(t)\,\Delta t\,\mathbf{I}) \end{aligned}$$

where $$\mathbf{y} \sim p_t$$. We track the density through each move.

### Step 1: The drift transports the density

For small $$\Delta t$$, the map $$\mathbf{y} \mapsto \mathbf{u}$$ is invertible, with $$\mathbf{y} = \mathbf{u} - \mathbf{f}(\mathbf{u},t)\,\Delta t + \mathcal{O}(\Delta t^2)$$. By the change-of-variables formula, the density of $$\mathbf{u}$$ is

$$q(\mathbf{u}) = p_t(\mathbf{y})\,\left\lvert\det \frac{\partial \mathbf{y}}{\partial \mathbf{u}}\right\rvert$$

Each factor contributes one correction of order $$\Delta t$$. The density is evaluated at a shifted point:

$$p_t(\mathbf{y}) = p_t(\mathbf{u}) - \Delta t\;\mathbf{f} \cdot \nabla p_t(\mathbf{u}) + \mathcal{O}(\Delta t^2)$$

The map also stretches or compresses volume. Using $$\det(\mathbf{I} - \mathbf{A}\,\Delta t) = 1 - \operatorname{tr}(\mathbf{A})\,\Delta t + \mathcal{O}(\Delta t^2)$$,

$$\left\lvert\det \frac{\partial \mathbf{y}}{\partial \mathbf{u}}\right\rvert = 1 - \Delta t\;\nabla \cdot \mathbf{f} + \mathcal{O}(\Delta t^2)$$

Multiplying the two and applying the product rule $$\mathbf{f} \cdot \nabla p + (\nabla \cdot \mathbf{f})\,p = \nabla \cdot (\mathbf{f}\,p)$$ gives

$$q(\mathbf{u}) = p_t(\mathbf{u}) - \Delta t\;\nabla \cdot (\mathbf{f}\,p_t)(\mathbf{u}) + \mathcal{O}(\Delta t^2)$$

This is the transport term. The divergence combines two effects: particles arrive from a place with a different density, and the flow changes how tightly they are packed.

### Step 2: The noise blurs the density

A particle reaches $$\mathbf{x}$$ after a kick $$\boldsymbol{\epsilon}$$ only if it was at $$\mathbf{x} - \boldsymbol{\epsilon}$$. Averaging over kicks,

$$p_{t+\Delta t}(\mathbf{x}) = \mathbb{E}_{\boldsymbol{\epsilon}}\bigl[q(\mathbf{x} - \boldsymbol{\epsilon})\bigr]$$

The new density is a local average of the old one. In one dimension, with $$\epsilon \sim \mathcal{N}(0, \sigma^2)$$ and $$\sigma^2 = g^2\,\Delta t$$, a Taylor expansion around $$x$$ gives

$$\begin{aligned} \mathbb{E}\bigl[q(x - \epsilon)\bigr] = q(x) &- \underbrace{\mathbb{E}[\epsilon]}_{0}\,q' + \frac{1}{2}\underbrace{\mathbb{E}[\epsilon^2]}_{g^2 \Delta t}\,q'' \\ &- \frac{1}{6}\underbrace{\mathbb{E}[\epsilon^3]}_{0}\,q^{(3)} + \frac{1}{24}\underbrace{\mathbb{E}[\epsilon^4]}_{3 g^4 \Delta t^2}\,q^{(4)} - \cdots \end{aligned}$$

This expansion explains why the noise contributes exactly two spatial derivatives:

- **The first derivative cancels.** A typical kick has size $$\sqrt{\Delta t}$$, which is much larger than $$\Delta t$$. If kicks did not average to zero, their effect would diverge after dividing by $$\Delta t$$.
- **The second derivative survives.** The squared kick has mean $$g^2\,\Delta t$$, the same order as the time step.
- **Higher derivatives vanish.** Odd moments are zero by symmetry, and even moments from the fourth onward are $$\mathcal{O}(\Delta t^2)$$.

The first two points are the slope and curvature argument again. The linear part of the density averages out, and the quadratic part does not. The third point is new: it shows that nothing beyond curvature matters in the limit.

In $$D$$ dimensions, the coordinates of $$\boldsymbol{\epsilon}$$ are independent, so $$\mathbb{E}[\epsilon_i \epsilon_j] = g^2\,\Delta t\,\delta_{ij}$$. Only the diagonal of the Hessian remains, and its sum is the Laplacian:

$$p_{t+\Delta t}(\mathbf{x}) = q(\mathbf{x}) + \frac{g^2(t)\,\Delta t}{2}\,\Delta q(\mathbf{x}) + \mathcal{O}(\Delta t^2)$$

### Step 3: Combine and take the limit

Substitute $$q$$ from Step 1. Its drift correction is already of order $$\Delta t$$, so blurring it changes only the $$\mathcal{O}(\Delta t^2)$$ remainder:

$$p_{t+\Delta t} - p_t = -\Delta t\;\nabla \cdot (\mathbf{f}\,p_t) + \frac{g^2(t)\,\Delta t}{2}\,\Delta p_t + \mathcal{O}(\Delta t^2)$$

Dividing by $$\Delta t$$ and letting $$\Delta t \to 0$$ gives the Fokker-Planck equation.

## A Solution We Can Check

Take the one-dimensional Ornstein-Uhlenbeck process, a time-rescaled version of the constant-rate forward process used in diffusion models:

$$dx = -x\,dt + \sqrt{2}\,dw$$

Here $$f = -x$$ and $$g^2/2 = 1$$, so the Fokker-Planck equation reads $$\partial_t p = \partial_x(x\,p) + \partial_x^2 p$$.

Start from a Gaussian $$\mathcal{N}(m_0, v_0)$$ and guess that the density stays Gaussian with mean $$m(t)$$ and variance $$v(t)$$. Write $$r = x - m$$. Divide both sides by $$p$$ and use $$\partial_x \log p = -r/v$$. The left side becomes

$$\frac{\partial_t p}{p} = -\frac{\dot v}{2v} + \frac{\dot m}{v}\,r + \frac{\dot v}{2v^2}\,r^2$$

and the right side, after substituting $$x = r + m$$, becomes

$$\frac{\partial_x(x\,p) + \partial_x^2 p}{p} = \Bigl(1 - \frac{1}{v}\Bigr) - \frac{m}{v}\,r + \Bigl(\frac{1}{v^2} - \frac{1}{v}\Bigr) r^2$$

Matching powers of $$r$$ leaves two ordinary differential equations, $$\dot m = -m$$ and $$\dot v = 2 - 2v$$, with solutions

$$m(t) = m_0\,e^{-t}, \qquad v(t) = 1 + (v_0 - 1)\,e^{-2t}$$

The mean decays to zero and the variance approaches one, whatever the starting point. The process forgets its initial condition and converges to $$\mathcal{N}(0,1)$$.

The Fokker-Planck equation is linear in $$p$$, so a mixture of solutions is also a solution. An equal mixture of Gaussians started at $$\pm 1.7$$ with standard deviation $$0.3$$ therefore has a closed-form density at every time. It is a small stand-in for a data distribution with two modes, and it is the example in the opening figure and the interval figure. (The figure of the two fluxes used the same SDE in the plane, with three Gaussians.) We can compare the exact density with a direct simulation:

{% include figure.liquid loading="eager" path="assets/img/blog/fp_simulation_check.svg" alt="Histograms of simulated particles at three times, with the exact density curve closely following each histogram." class="img-fluid rounded" zoomable=true caption="Exact Fokker-Planck solution (curve) against a histogram of 100,000 particles simulated with Euler-Maruyama (time step 0.005). The particles never see the density equation, yet their histogram follows its solution." %}

## What It Gives Diffusion Models

### The probability-flow ODE

The diffusion flux can be written as density times velocity. Where $$p_t > 0$$, we have $$\nabla p_t = p_t\,\nabla \log p_t$$, so the total flux becomes

$$\mathbf{J}_t = \mathbf{f}\,p_t - \frac{g^2}{2}\,\nabla p_t = \Bigl[\mathbf{f} - \frac{g^2}{2}\,\nabla \log p_t\Bigr]\,p_t$$

The Fokker-Planck equation is now a continuity equation with a single velocity field and no diffusion term. It is also the equation for the density of particles that follow this velocity deterministically:

> **Probability-flow ODE.** Started from $$\mathbf{x}(0) \sim p_0$$, the ODE
>
> $$\frac{d\mathbf{x}}{dt} = \mathbf{f}(\mathbf{x}, t) - \frac{g^2(t)}{2}\,\nabla \log p_t(\mathbf{x})$$
>
> has the same marginal density $$p_t$$ as the SDE at every time $$t$$.
{: .block-lemma }

The only unknown is the score $$\nabla \log p_t$$. This is the quantity that a score network, or equivalently a DDPM noise predictor (<span id="cite-ho2020"></span>[Ho et al., 2020](#ref-ho2020)), learns to approximate. With it, we can integrate the ODE from $$T$$ to $$0$$ and turn noise into data. Flow matching (<span id="cite-lipman2023"></span>[Lipman et al., 2023](#ref-lipman2023)) starts from the same continuity equation but learns a velocity field directly, without needing an SDE.

Equal marginals do not mean equal paths. ODE trajectories are smooth and cannot cross, while SDE paths are rough and cross freely. In our example, no ODE trajectory passes from one side of zero to the other, although many SDE paths do.

{% include animation.liquid path="assets/img/blog/fp_sde_vs_ode.webp" still="assets/img/blog/fp_sde_vs_ode-still.webp" alt="Two panels over the same shaded density, with ten particles moving forward in time. Left: jagged SDE paths that cross each other. Right: smooth probability-flow ODE paths that do not cross." caption="Ten trajectories from the same starting points, drawn over the same density \(p_t(x)\) (shading). Dots are colored by the mode they start in. (a) SDE paths are rough and switch sides. (b) Probability-flow ODE trajectories are smooth and never cross. Both processes have the same density at every time." %}

### The reverse-time SDE

We can also run the process backward with noise. Let $$\tau = T - t$$ and let $$q_\tau = p_{T-\tau}$$ be the density in reversed time. Reversing time flips the sign of the Fokker-Planck equation:

$$\frac{\partial q_\tau}{\partial \tau} = \nabla \cdot (\mathbf{f}\,q_\tau) - \frac{g^2}{2}\,\Delta q_\tau$$

with $$\mathbf{f}$$ and $$g$$ evaluated at $$t = T - \tau$$. The Laplacian now has the wrong sign: it would sharpen the density, and no noise can do that. To fix the sign, write $$-\frac{g^2}{2}\Delta q = -g^2\,\Delta q + \frac{g^2}{2}\Delta q$$ and absorb the first part into the drift, using $$\Delta q = \nabla \cdot (q\,\nabla \log q)$$:

$$\frac{\partial q_\tau}{\partial \tau} = -\nabla \cdot \Bigl[\bigl(-\mathbf{f} + g^2\,\nabla \log q_\tau\bigr)\,q_\tau\Bigr] + \frac{g^2}{2}\,\Delta q_\tau$$

This is a Fokker-Planck equation again, so we can read off its SDE:

> **Reverse-time SDE.** Started from $$p_T$$ and run forward in $$\tau$$, the process
>
> $$d\mathbf{x} = \bigl[-\mathbf{f}(\mathbf{x}, t) + g^2(t)\,\nabla \log p_t(\mathbf{x})\bigr]\,d\tau + g(t)\,d\bar{\mathbf{w}}(\tau)$$
>
> has marginal density $$p_t$$ at every time $$t = T - \tau$$. Here $$\bar{\mathbf{w}}$$ is a Brownian motion in $$\tau$$.
{: .block-lemma }

The score appears with weight $$g^2$$ here and $$g^2/2$$ in the ODE. The extra half compensates for the noise injected along the way.

Our argument matches only the marginals. <span id="cite-anderson1982"></span>[Anderson (1982)](#ref-anderson1982) showed, under regularity conditions, that this SDE also reproduces the law of the entire time-reversed path. Comparing laws of paths rather than marginals needs different tools, which the post on [path measures](/blog/2026/path-measures-generative-models/) develops.

## Appendix: Derivation via Itô Calculus {#ito-calculus}

The main derivation discretized the SDE and expanded the density without controlling the errors. Itô calculus gives a cleaner argument. It works with the exact process and puts the derivatives on a smooth test function instead of the unknown density. We introduce the two facts it needs and take Itô's lemma itself from the standard theory (<span id="cite-oksendal2003"></span>[Øksendal, 2003](#ref-oksendal2003)).

### The Itô integral

Brownian paths are continuous but, with probability one, nowhere differentiable. The expression $$d\mathbf{w}/dt$$ has no meaning as an ordinary derivative, so an SDE is shorthand for an integral equation, and we must define integration against $$\mathbf{w}$$.

> **Itô integral.** Let $$\mathbf{H}(t) \in \mathbb{R}^D$$ be continuous and depend only on information available up to time $$t$$. Then
>
> $$\int_0^T \mathbf{H}(t) \cdot d\mathbf{w}(t) = \lim_{n \to \infty} \sum_{k=0}^{n-1} \mathbf{H}(t_k) \cdot \bigl[\mathbf{w}(t_{k+1}) - \mathbf{w}(t_k)\bigr]$$
>
> where the limit is in probability as the partition is refined.
{: .block-definition }

The integrand is evaluated at the left endpoint, before the next increment is known. Two facts follow:

- **Zero mean.** Each increment is independent of $$\mathbf{H}(t_k)$$ and has mean zero. If $$\mathbb{E}\int_0^T \lVert\mathbf{H}\rVert^2 dt < \infty$$, the integral is a martingale and its expectation is zero.
- **Non-zero quadratic variation.** Increments have size $$\sqrt{dt}$$, so their squares add up to something of order one. The usual shorthand is $$dw_i\,dw_j = \delta_{ij}\,dt$$, with $$dt\,dt = dt\,dw_i = 0$$. This is the same scaling that kept the second derivative in Step 2.

> **Example: $$\int_0^T w\,dw$$ in one dimension.** Write $$w_k = w(t_k)$$ and use $$a(b-a) = \frac{1}{2}(b^2 - a^2) - \frac{1}{2}(b-a)^2$$:
>
> $$\begin{aligned} \sum_k w_k\,(w_{k+1} - w_k) &= \frac{1}{2}\,w(T)^2 - \frac{1}{2}\sum_k (w_{k+1} - w_k)^2 \\ &\longrightarrow\; \frac{1}{2}\,w(T)^2 - \frac{1}{2}\,T \end{aligned}$$
>
> The squared increments have total mean $$T$$, and the variance of their sum vanishes as the partition is refined. Ordinary calculus would give only $$\frac{1}{2}w(T)^2$$.
>
> Evaluating at the right endpoint instead gives $$\frac{1}{2}\,w(T)^2 + \frac{1}{2}\,T$$. This is the **backward Itô integral**, which appears when a process is described in reversed time. For smooth paths the two choices agree. Here they differ by the full quadratic variation $$T$$.
{: .block-example }

### Itô's lemma

The example shows that the chain rule gains a second-order term. Itô's lemma states this in general.

> **Itô's lemma.** For $$d\mathbf{x} = \mathbf{f}\,dt + g\,d\mathbf{w}$$ and a smooth function $$\varphi(\mathbf{x})$$,
>
> $$d\varphi(\mathbf{x}(t)) = \Bigl(\mathbf{f} \cdot \nabla \varphi + \frac{g^2}{2}\,\Delta \varphi\Bigr)\,dt + g\,\nabla \varphi \cdot d\mathbf{w}$$
{: .block-lemma }

To remember the formula, expand $$\varphi$$ to second order and apply the multiplication rules. The quadratic term is $$\frac{1}{2}\sum_{i,j} \partial_i \partial_j \varphi\,dx_i\,dx_j = \frac{g^2}{2}\,\Delta\varphi\,dt$$, since only products with $$i = j$$ remain. This is a mnemonic, not a proof.

### From the lemma to the density

Take any smooth, compactly supported test function $$\varphi$$. Assume that the SDE has a solution with density $$p_t$$ and that $$\mathbf{f}$$ and $$g$$ are bounded on the support of $$\varphi$$ over $$[0,T]$$. Integrate Itô's lemma from $$s$$ to $$t$$ and take expectations. The integrand $$g\,\nabla\varphi$$ is bounded, so the stochastic integral has mean zero:

$$\mathbb{E}\bigl[\varphi(\mathbf{x}(t))\bigr] - \mathbb{E}\bigl[\varphi(\mathbf{x}(s))\bigr] = \int_s^t \mathbb{E}\Bigl[\mathbf{f} \cdot \nabla\varphi + \frac{g^2}{2}\,\Delta\varphi\Bigr]\,dr$$

Writing the expectations as integrals against the density gives

$$\int \varphi\,(p_t - p_s)\,d\mathbf{x} = \int_s^t\!\!\int \Bigl(\mathbf{f} \cdot \nabla\varphi + \frac{g^2}{2}\,\Delta\varphi\Bigr)\,p_r\,d\mathbf{x}\,dr$$

This is the **weak form** of the Fokker-Planck equation. It holds for every test function and never differentiates $$p$$.

If $$\mathbf{f}$$ and $$p$$ are smooth enough to differentiate, we can go further. Integrate by parts, once for the drift and twice for the Laplacian. The boundary terms vanish because $$\varphi$$ has compact support:

$$\int \varphi\,(p_t - p_s)\,d\mathbf{x} = \int_s^t\!\!\int \varphi\,\Bigl[-\nabla \cdot (\mathbf{f}\,p_r) + \frac{g^2}{2}\,\Delta p_r\Bigr]\,d\mathbf{x}\,dr$$

Divide by $$t - s$$ and let $$s \to t$$. Both sides are integrals against the same arbitrary $$\varphi$$, and the functions multiplying it are continuous, so they must be equal at every point:

$$\frac{\partial p_t}{\partial t} = -\nabla \cdot (\mathbf{f}\,p_t) + \frac{g^2}{2}\,\Delta p_t$$

---

## References

- <span id="ref-ho2020"></span>Ho, J., Jain, A. & Abbeel, P. (2020). Denoising Diffusion Probabilistic Models. [NeurIPS 2020](https://proceedings.neurips.cc/paper/2020/hash/4c5bcfec8584af0d967f1ab10179ca4b-Abstract.html). <a href="#cite-ho2020" class="reversefootnote" role="doc-backlink">↩</a>
- <span id="ref-song2021"></span>Song, Y., Sohl-Dickstein, J., Kingma, D. P., Kumar, A., Ermon, S. & Poole, B. (2021). Score-Based Generative Modeling through Stochastic Differential Equations. [ICLR 2021](https://openreview.net/forum?id=PxTIG12RRHS). <a href="#cite-song2021" class="reversefootnote" role="doc-backlink">↩</a>
- <span id="ref-lipman2023"></span>Lipman, Y., Chen, R. T. Q., Ben-Hamu, H., Nickel, M. & Le, M. (2023). Flow Matching for Generative Modeling. [ICLR 2023](https://openreview.net/forum?id=PqvMRDCJT9t). <a href="#cite-lipman2023" class="reversefootnote" role="doc-backlink">↩</a>
- <span id="ref-lai2025"></span>Lai, C.-H., Song, Y., Kim, D., Mitsufuji, Y. & Ermon, S. (2025). The Principles of Diffusion Models. [arXiv:2510.21890](https://arxiv.org/abs/2510.21890). <a href="#cite-lai2025" class="reversefootnote" role="doc-backlink">↩</a>
- <span id="ref-anderson1982"></span>Anderson, B. D. O. (1982). Reverse-time diffusion equation models. [Stochastic Processes and their Applications, 12(3), 313–326](https://doi.org/10.1016/0304-4149%2882%2990051-5). <a href="#cite-anderson1982" class="reversefootnote" role="doc-backlink">↩</a>
- <span id="ref-oksendal2003"></span>Øksendal, B. (2003). Stochastic Differential Equations: An Introduction with Applications (6th ed.). [Springer](https://doi.org/10.1007/978-3-642-14394-6). <a href="#cite-oksendal2003" class="reversefootnote" role="doc-backlink">↩</a>
