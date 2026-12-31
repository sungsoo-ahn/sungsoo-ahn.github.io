---
layout: post
title: "The Fokker-Planck Equation"
date: 2026-02-04
last_updated: 2026-12-31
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
<em>Note: This post is based on material I previously studied with <a href="https://scholar.google.com/citations?user=YS0xOOMAAAAJ&hl=ko">Minkyu Kim</a>. It uses only multivariate calculus and probability. My post on <a href="/blog/2026/ito-calculus/#fokker-planck">Itô calculus</a> derives the same equation from Itô's lemma.</em>
</p>

## Introduction

In diffusion models, we typically specify how to perturb a single data point, e.g., by adding a small amount of Gaussian noise at each time step. Given this procedure, how can we characterize the *distribution* of the perturbed data at an arbitrary time?

When this procedure, called the forward process, is given by a stochastic differential equation (SDE), the corresponding equation for the marginal density is called the **Fokker-Planck equation**. If you have read the paper on score-based generative modeling (<span id="cite-song2021"></span>[Song et al., 2021](#ref-song2021)), you might have encountered this equation in the derivation of the probability-flow ODE.

In this post, I will explain where the Fokker-Planck equation comes from and how we can use it to derive both the probability-flow ODE and the reverse-time SDE. We will also consider a simple example for which we can compute the marginal density analytically.

## From Paths to Densities

Consider a process in $$\mathbb{R}^D$$ that starts from a random point and is pushed by a drift and by noise:

> **SDE.** For $$t \in [0,T]$$ and $$\mathbf{x}(0) \sim p_0$$,
>
> $$d\mathbf{x}(t) = \note{amber}{\mathbf{f}(\mathbf{x}(t), t)\,dt}{drift} + \note{teal}{g(t)\,d\mathbf{w}(t)}{noise}$$
>
> The drift $$\mathbf{f}: \mathbb{R}^D \times [0,T] \to \mathbb{R}^D$$ is a velocity, the diffusion coefficient $$g: [0,T] \to \mathbb{R}$$ sets the noise strength, and $$\mathbf{w}(t)$$ is a $$D$$-dimensional Brownian motion.
{: .block-definition }

Over a short time $$\Delta t$$, the drift moves the particle by about $$\mathbf{f}\,\Delta t$$. How large is the noise over the same time? Brownian motion moves by a Gaussian amount with mean zero and variance $$\Delta t$$ in each coordinate, independent of everything that happened before. The variance has to be proportional to the time because the variances of independent kicks add up: two intervals of length $$\Delta t$$ should give the same spread as a single interval of length $$2\Delta t$$. Hence, a typical kick has size $$\sqrt{\Delta t}$$, which is much larger than $$\Delta t$$ when $$\Delta t$$ is small. The post on [Itô calculus](/blog/2026/ito-calculus/) explains what this implies for the paths. Here, we are interested in the density.

Given an initial point, we obtain different trajectories depending on the realization of the Brownian motion. In particular, at each time step, the particle moves by $$\mathbf{f}\,dt$$ due to the drift and by $$g\,d\mathbf{w}$$ due to the noise. Now suppose that we independently simulate a large number of trajectories from the same initial distribution. How would the histogram of their positions change over time?

{% include animation.liquid path="assets/img/blog/fp_paths_movie.webp" still="assets/img/blog/fp_paths_movie-still.webp" alt="Three-dimensional view in which a density curve sweeps forward in time while rough sample paths grow on the floor behind it. Two separate peaks at time zero merge into one bell curve." caption="Paths and density for the SDE with drift \(f = -x\), which pulls every particle toward zero, and noise strength \(g = \sqrt{2}\). We compute this example exactly later in the post. Each thread on the floor is one random path, dark or light depending on the peak it starts from. The moving curve is the exact density \(p_t(x)\), which leaves a copy behind at four times. Paths are unpredictable one by one, but the density evolves smoothly from two peaks to a single bell curve." %}

As we increase the number of samples and decrease the bin size appropriately, the histogram approximates the marginal density $$p_t(\mathbf{x})$$, which is the moving curve above. Interestingly, although every path is random, the evolution of this density is deterministic and is given by

> **Fokker-Planck equation.** The density of $$\mathbf{x}(t)$$ satisfies
>
> $$\frac{\partial p_t(\mathbf{x})}{\partial t} = \note{amber}{-\nabla \cdot \bigl[\mathbf{f}(\mathbf{x},t)\,p_t(\mathbf{x})\bigr]}{transport by drift} + \note{teal}{\frac{g^2(t)}{2}\,\Delta p_t(\mathbf{x})}{spreading by noise}$$
>
> where $$\nabla \cdot$$ is the divergence and $$\Delta = \sum_{i=1}^{D} \partial^2/\partial x_i^2$$ is the Laplacian, both in $$\mathbf{x}$$.
{: .block-lemma }

We assume that $$g$$ depends only on time, as in standard diffusion models. If it also depends on $$\mathbf{x}$$, then $$g^2$$ moves inside the Laplacian: the second term becomes $$\frac{1}{2}\Delta\bigl[g^2(\mathbf{x},t)\,p_t(\mathbf{x})\bigr]$$.

## Building Intuition for the Fokker-Planck Equation

Why is it that the drift involves a first-order derivative, whereas the diffusion involves a second-order derivative? Also, where does the factor of $$\frac{1}{2}$$ come from?

To see this, let us consider the one-dimensional case. Suppose that we keep track of the number of particles in each bin of the histogram. To update this number, it suffices to count the particles entering and leaving the bin.

### Probability is conserved

Particles move, but they are never created or destroyed. The probability inside a small region can therefore change only through what crosses its boundary. Let $$\mathbf{J}_t(\mathbf{x})$$ be the probability flux, the net probability crossing a unit area per unit time. In one dimension, the density in a short interval changes by inflow minus outflow:

$$\frac{\partial p_t}{\partial t} \approx \frac{J_t(x) - J_t(x+\Delta x)}{\Delta x} \;\longrightarrow\; -\frac{\partial J_t}{\partial x}$$

{% include figure.liquid loading="eager" path="assets/img/blog/fp_flux_slab.svg" alt="A two-peaked density with an interval marked by dashed lines. A long arrow enters from the left, a short arrow leaves on the right, and the density inside the interval is slightly higher a moment later." class="img-fluid rounded" zoomable=true caption="Probability is conserved across an interval. More flows in at \(x\) than flows out at \(x+\Delta x\), so probability accumulates and the density inside rises. The blue curve is the exact density a short time later. Arrow lengths are proportional to the flux." %}

In $$D$$ dimensions, the flux is a vector whose component $$J_i$$ counts the net crossing in the direction of coordinate $$i$$. A small box has one pair of opposite faces for each coordinate, and each pair contributes inflow minus outflow, $$-\partial J_i/\partial x_i$$, as in one dimension. Adding them up gives the negative divergence, and we obtain the **continuity equation** $$\partial_t p_t = -\nabla \cdot \mathbf{J}_t$$. It holds for any motion that conserves probability. What makes the Fokker-Planck equation specific is the flux itself, so we need to know how much probability the drift and the noise each carry.

### Where the flux comes from

We can approximate the displacement of each particle over a short time interval $$\Delta t$$ by discretizing the SDE using the Euler-Maruyama method.

$$\mathbf{x}_{t+\Delta t} = \mathbf{x}_t + \mathbf{f}(\mathbf{x}_t, t)\,\Delta t + g(t)\sqrt{\Delta t}\;\mathbf{z}, \qquad \mathbf{z} \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$$

The drift moves the particle by an amount proportional to $$\Delta t$$, while the typical kick is proportional to $$\sqrt{\Delta t}$$, as we saw above. This difference in scale will explain the form of the equation.

For simplicity, let us consider how much probability crosses a point $$x$$ in one dimension, taking the positive direction to be from left to right.

**Drift.** Locally, we can approximate the drift by a constant. Hence, each particle moves by $$f\,\Delta t$$. If $$f > 0$$, the particles that cross $$x$$ are exactly those within a distance $$f\,\Delta t$$ to its left. That strip has width $$f\,\Delta t$$ and density $$p_t(x)$$, so it holds probability $$f\,\Delta t \cdot p_t(x)$$.

{% include animation.liquid path="assets/img/blog/fp_drift_crossing.webp" still="assets/img/blog/fp_drift_crossing-still.webp" alt="Dots fill the area under a density that decreases to the right. All dots move right by the same distance, and the amber ones, which started in a strip of that width, end up on the other side of the line at x. Next to it, an amber rectangle with that width and the height of the density." caption="Particles near \(x\) under the drift. The dots are spread evenly under the density \(p_t\) (purple), so equal areas hold equal probability. Every particle moves right by \(f\Delta t\). The ones that cross \(x\) (amber) come from the pale strip of width \(f\Delta t\), and the area of that strip is the probability that crosses." %}

Dividing by $$\Delta t$$ gives the drift flux:

$$J_{\text{drift}} = f\,p_t$$

More particles cross when they move faster or when they are packed more densely.

**Diffusion.** Unlike the drift, a Gaussian kick moves each particle by a different distance. To keep the count simple, let every particle jump by exactly $$\sigma = g\sqrt{\Delta t}$$, to the right or to the left with equal probability. This choice preserves the mean and variance of the noise.

Now we can reuse the argument for the drift, once for each direction. Half of the particles jump to the right. The direction does not depend on where a particle is, so this half has density $$\frac{1}{2}p_t$$ everywhere. All of these particles move by the same distance $$\sigma$$, so the ones that cross $$x$$ are exactly those within a distance $$\sigma$$ to its left. The probability that crosses is again the width of the strip times the density in it:

$$\note{gray}{\sigma}{width} \cdot \note{teal}{\frac{1}{2}\,p_t\Bigl(x - \frac{\sigma}{2}\Bigr)}{density of the right-jumpers}$$

The other half jumps to the left, and the ones that cross $$x$$ are those within a distance $$\sigma$$ to its right. They carry $$\sigma \cdot \frac{1}{2}\,p_t(x + \frac{\sigma}{2})$$ the other way.

For the drift, we simply used the density at $$x$$. Here, that would make the two crossings equal and hide the net flow, which is the small difference between them. This is why we take the density at the middle of each strip, at $$x \mp \frac{\sigma}{2}$$. These two midpoints are a distance $$\sigma$$ apart, so their densities differ by about $$\sigma\,\partial_x p_t$$. The net probability crossing $$x$$ from left to right is therefore

$$\begin{aligned} &\note{teal}{\sigma \cdot \frac{1}{2}\,p_t\Bigl(x - \frac{\sigma}{2}\Bigr)}{right-jumpers} - \note{rose}{\sigma \cdot \frac{1}{2}\,p_t\Bigl(x + \frac{\sigma}{2}\Bigr)}{left-jumpers} \\[2.8em] &\qquad \approx \; \sigma \cdot \frac{1}{2}\Bigl(-\sigma\,\frac{\partial p_t}{\partial x}\Bigr) = -\frac{\sigma^2}{2}\,\frac{\partial p_t}{\partial x} \end{aligned}$$

Where does the square come from? We can see it by drawing both crossings as areas and subtracting them:

{% include animation.liquid path="assets/img/blog/fp_noise_crossing.webp" still="assets/img/blog/fp_noise_crossing-still.webp" alt="Three panels joined by a minus and an equals sign. Left: half of the particles jump right by sigma, and a teal strip crosses the line at x. Middle: the other half jumps left, and a smaller rose strip crosses. Right: the rose strip is folded over the line onto the teal strip, and a teal triangle with base sigma remains." caption="The two crossings and their difference, with the matching term of the equation below each panel. The purple line is the density \(\frac{1}{2}p_t\) of each half, drawn straight because we are close to \(x\), and it moves with its particles. Left: the right-jumpers that cross \(x\) (teal). Middle: the left-jumpers that cross \(x\) (rose). Right: both strips before the jump. Folding the rose strip over the line at \(x\) cancels the part that the two have in common and leaves the teal triangle." %}

In the last panel, the common part cancels and a triangle is left over. Its base is the width of a strip, $$\sigma$$. Its height is the difference between $$\frac{1}{2}p_t(x-\sigma)$$ and $$\frac{1}{2}p_t(x+\sigma)$$. These points are $$2\sigma$$ apart, so the height is $$\frac{1}{2} \cdot 2\sigma\,\lvert\partial_x p_t\rvert = \sigma\,\lvert\partial_x p_t\rvert$$. The area is $$\frac{1}{2} \cdot \sigma \cdot \sigma\,\lvert\partial_x p_t\rvert$$, which is the net crossing above. In other words, a larger kick counts twice: it reaches particles from farther away, and it compares densities that are farther apart.

Because of this square, the noise keeps up with the drift. Although a typical kick is proportional to $$\sqrt{\Delta t}$$, the net crossing is proportional to $$\sigma^2 = g^2\,\Delta t$$. Dividing by $$\Delta t$$ gives the diffusion flux:

$$J_{\text{diffusion}} = -\frac{g^2}{2}\,\frac{\partial p_t}{\partial x}$$

Here, we assumed that each particle moves to the left or to the right with the same probability. Then why is there a nonzero flux? Simply because there are more particles on one side of the boundary than on the other. In particular, if the density is locally constant, the two strips are equal and nothing is left over.

The same count works along each coordinate. Adding the two fluxes and inserting them into the continuity equation gives

$$\frac{\partial p_t}{\partial t} = -\nabla \cdot \mathbf{J}_t, \qquad \mathbf{J}_t = \note{amber}{\mathbf{f}\,p_t}{drift flux} \; \note{teal}{-\,\frac{g^2}{2}\,\nabla p_t}{diffusion flux}$$

This is the Fokker-Planck equation, because the divergence of the gradient $$\nabla p_t$$ is the Laplacian $$\Delta p_t$$. It also answers the two questions we started with. Conservation of probability puts one derivative on both fluxes. The diffusion flux already contains a derivative, since it compares the two sides of a point, so the noise ends up with two. The factor of $$\frac{1}{2}$$ is there because only half of the particles jump in each direction.

What do two derivatives do to a density? Let us apply only the noise to the two-peaked density from before:

{% include figure.liquid loading="eager" path="assets/img/blog/fp_noise_alone.svg" alt="A two-peaked density with small teal arrows below it that point away from each peak. A dashed curve shows the density a moment later: lower at both peaks, higher in the valley and in the tails." class="img-fluid rounded" zoomable=true caption="The noise acting alone on the density at \(t = 0.3\). Teal arrows show the diffusion flux, with length proportional to its size. The dashed curve is the exact density a short time later. It is lower where the arrows point apart (rose) and higher where they point toward each other (blue)." %}

The arrows point down the slope, away from each peak. At a peak, probability leaves on both sides, so the density falls. In the valley, it arrives from both sides, so the density rises. Between them, the solid and dashed curves cross where the density is closest to a straight line. There, as much probability arrives from one side as leaves on the other.

### The two fluxes together

So far, we have considered the drift and the noise separately. Do they work together or against each other? In the plane, we can see that this depends on the location:

{% include figure.liquid loading="eager" path="assets/img/blog/fp_probability_flux.svg" alt="Three square panels showing a planar density with three clusters. Drift arrows point toward the center, diffusion arrows point outward from each cluster, and their sum moves probability from the clusters into the space between them." class="img-fluid rounded" zoomable=true caption="The two fluxes and their sum in the plane, for \(\mathbf{f} = -\mathbf{x}\) and \(g = \sqrt{2}\), shortly after starting from three Gaussian clusters. Purple shading and contours show the density. Drift carries probability toward the origin, and diffusion carries it down the slope, away from each peak. On the outer side of a cluster they oppose each other; on the inner side they add up. In the last panel, the density falls (red) where the total flux diverges and rises (blue) where it converges. Arrow lengths share one scale. The red and blue scales are set separately so that both are visible." %}

Letting time run shows where this leads. Below is the same planar density drawn as a surface, with the exact rate of change as its color:

{% include animation.liquid path="assets/img/blog/fp_density_surface.webp" still="assets/img/blog/fp_density_surface-still.webp" alt="A surface with three sharp peaks. The peaks are colored rose and sink while the blue region around and between them rises, until the surface becomes a single smooth hill." caption="The planar density from the previous figure over time. Height is \(p_t(\mathbf{x})\), and thin lines join points of equal height. Color shows the exact \(\partial_t p_t\): rose where the density falls, blue where it rises, and pale where it barely changes. The peaks drain into the space between them. As the density approaches equilibrium, the two fluxes cancel and the color fades." %}

What does the density look like once it stops changing? In this example, the two fluxes balance at every point. More generally, if $$g$$ is constant and $$\mathbf{f} = -\nabla U$$ for a potential $$U$$, then $$\mathbf{J} = \mathbf{0}$$ for $$p \propto \exp(-2U/g^2)$$, whenever this can be normalized. This is the Boltzmann distribution, discussed further in the post on [ensembles and thermostats](/blog/2026/ensembles-thermostats-barostats/).

## Deriving the Equation

Counting crossings gave the right equation, but it used a fixed kick size and treated drift and noise separately. We now repeat the argument with the actual Gaussian kicks in $$D$$ dimensions, and track the density itself instead of the flux. The derivation follows the discretization argument of <span id="cite-lai2025"></span>[Lai et al., 2025](#ref-lai2025). It is heuristic: we assume that $$\mathbf{f}$$ and $$p_t$$ are smooth and that expansions can be integrated term by term. We also replace the SDE by one Euler-Maruyama step. This changes the density after a time $$\Delta t$$ only by an amount of order $$\Delta t^2$$, which vanishes when we divide by $$\Delta t$$. We therefore write $$p_{t+\Delta t}$$ for the density after this step.

Split one Euler-Maruyama step into a drift move followed by a noise move:

$$\begin{aligned} \mathbf{u} &= \mathbf{y} + \mathbf{f}(\mathbf{y}, t)\,\Delta t \\ \mathbf{x} &= \mathbf{u} + \boldsymbol{\epsilon}, \qquad \boldsymbol{\epsilon} \sim \mathcal{N}(\mathbf{0},\, g^2(t)\,\Delta t\,\mathbf{I}) \end{aligned}$$

where $$\mathbf{y} \sim p_t$$. We track the density through each move.

### Step 1: The drift transports the density

The drift move is not random, so we can find the density of $$\mathbf{u}$$ with the change-of-variables formula. For this, the map $$\mathbf{y} \mapsto \mathbf{u}$$ has to be invertible. If the derivatives of $$\mathbf{f}$$ are bounded, two different points cannot be moved to the same place in a sufficiently short time. The map is then invertible for small $$\Delta t$$, with $$\mathbf{y} = \mathbf{u} - \mathbf{f}(\mathbf{u},t)\,\Delta t + \mathcal{O}(\Delta t^2)$$, and the density of $$\mathbf{u}$$ is

$$q(\mathbf{u}) = p_t(\mathbf{y})\,\left\lvert\det \frac{\partial \mathbf{y}}{\partial \mathbf{u}}\right\rvert$$

To see what the two factors do, let us apply the drift $$f = -x$$ of our example to the two-peaked density:

{% include animation.liquid path="assets/img/blog/fp_transport.webp" still="assets/img/blog/fp_transport-still.webp" loading="lazy" alt="A two-peaked density above and the density after the drift below. Slanted lines join each starting point to where it lands, closer to zero. An amber strip of the upper density lands as a narrower and taller strip of the lower one." caption="The drift move for \(f = -x\) in one dimension, with an exaggerated step \(\Delta t = 0.15\). Top: the density \(p_t\) at \(t = 0.1\). Bottom: the density \(q\) after the move; the dashed curve is \(p_t\) again for comparison. Each line joins a starting point \(\mathbf{y}\) to the point \(\mathbf{u}\) where it lands. The two amber strips contain the same particles, so they have the same area." %}

Every line leans toward zero, because this drift pulls each particle there. Follow the amber strip. The particles that land at $$\mathbf{u}$$ started at $$\mathbf{y}$$, so we read the density there. This is the first factor. The lines also come closer together on the way down, so the same particles now share a narrower strip and their density goes up. This is the second factor, which equals $$1/(1 - \Delta t) \approx 1.18$$ here.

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

The new density is a local average of the old one. We can watch this average being taken one point at a time:

{% include animation.liquid path="assets/img/blog/fp_blur.webp" still="assets/img/blog/fp_blur-still.webp" loading="lazy" alt="A teal Gaussian window hangs below a two-peaked purple density. As it slides from left to right, a dot at its center traces a teal curve with lower peaks and a higher valley." caption="The noise move, starting from the density \(q\) of the previous figure (purple). The teal bell below the axis shows how likely a particle that arrives at \(x\) is to have come from each position, and the same weights tint the area under \(q\). The dot is the average of \(q\) with these weights. As \(x\) moves, it traces the new density \(p_{t+\Delta t}\) (teal)." %}

At a peak, the average includes lower values from both sides, so the new density is lower. In the valley, it includes higher values from both sides, so the new density is higher.

For a short time step, the teal bell is narrow, and the average depends only on the shape of $$q$$ close to $$x$$. This is why we can use a Taylor expansion. In one dimension, with $$\epsilon \sim \mathcal{N}(0, \sigma^2)$$ and $$\sigma^2 = g^2\,\Delta t$$, expanding around $$x$$ gives

$$\begin{aligned} \mathbb{E}\bigl[q(x - \epsilon)\bigr] = q(x) &- \note{gray}{\mathbb{E}[\epsilon]}{$0$}\,q' + \frac{1}{2}\note{teal}{\mathbb{E}[\epsilon^2]}{$g^2\,\Delta t$}\,q'' \\[2.8em] &- \frac{1}{6}\note{gray}{\mathbb{E}[\epsilon^3]}{$0$}\,q^{(3)} + \frac{1}{24}\note{gray}{\mathbb{E}[\epsilon^4]}{$3g^4\,\Delta t^2$}\,q^{(4)} - \cdots \end{aligned}$$

Why does the first derivative disappear while the second one stays? Let us draw the first three terms as a function of the kick $$\epsilon$$, each multiplied by the probability density of that kick. The expectation is then the area under the curve:

{% include figure.liquid loading="lazy" path="assets/img/blog/fp_taylor.svg" alt="Three curves plotted against the kick. The first is a purple bell. The second has a rose lobe below the axis on the left and an equal blue lobe above it on the right. The third has two equal blue lobes above the axis." class="img-fluid rounded" zoomable=true caption="The first three terms of the expansion, weighted by the density of the kick \(\epsilon\) and evaluated on the inner slope of the left peak of \(q\), at \(x = -0.62\) with \(\sigma = 0.3\). All panels share one vertical scale. Areas above the axis count as positive (purple, blue) and areas below as negative (rose). Below each panel is its total area, which is the expectation of that term." %}

In the middle panel, a kick to the right and an equal kick to the left contribute opposite amounts, so the two areas cancel. In the right panel, the kick is squared, so both directions contribute with the same sign and the area remains. It is $$\frac{1}{2}\sigma^2\,q'' = \frac{1}{2}g^2\,\Delta t\,q''$$, which is positive here because $$q$$ bends upward at this point.

We can now see the role of the scaling of the noise. Although its magnitude is of order $$\sqrt{\Delta t}$$, the first-order term vanishes in expectation since the noise has zero mean. The second-order term is proportional to the variance $$g^2\,\Delta t$$ and hence contributes to the time derivative after dividing by $$\Delta t$$.

How about the higher-order terms? The odd moments of a Gaussian with zero mean vanish, and the fourth and higher even moments are of order $$O(\Delta t^2)$$ or smaller. Hence, only the second-order term contributes in the limit. This is precisely the dependence on the curvature of the density that we observed in the previous section.

In $$D$$ dimensions, the coordinates of $$\boldsymbol{\epsilon}$$ are independent, so $$\mathbb{E}[\epsilon_i \epsilon_j] = g^2\,\Delta t\,\delta_{ij}$$. Only the diagonal of the Hessian remains, and its sum is the Laplacian:

$$p_{t+\Delta t}(\mathbf{x}) = q(\mathbf{x}) + \frac{g^2(t)\,\Delta t}{2}\,\Delta q(\mathbf{x}) + \mathcal{O}(\Delta t^2)$$

### Step 3: Combine and take the limit

Substitute $$q$$ from Step 1. Its drift correction is already of order $$\Delta t$$, so blurring it changes only the $$\mathcal{O}(\Delta t^2)$$ remainder:

$$p_{t+\Delta t} - p_t = \note{amber}{-\Delta t\;\nabla \cdot (\mathbf{f}\,p_t)}{drift} + \note{teal}{\frac{g^2(t)\,\Delta t}{2}\,\Delta p_t}{noise} + \mathcal{O}(\Delta t^2)$$

Dividing by $$\Delta t$$ and letting $$\Delta t \to 0$$ gives the Fokker-Planck equation.

This derivation expands the density itself, so it has to assume that the density is smooth. We can avoid this by following the average of a smooth function of the sample instead. This needs the chain rule for noisy paths, Itô's lemma, and I carry it out in the post on [Itô calculus](/blog/2026/ito-calculus/#fokker-planck).

## Example of the Ornstein-Uhlenbeck Process

The derivation was heuristic, so let us test its result on an example where everything can be computed. Take the one-dimensional Ornstein-Uhlenbeck process, a time-rescaled version of the constant-rate forward process used in diffusion models:

$$dx = -x\,dt + \sqrt{2}\,dw$$

Here $$f = -x$$ and $$g^2/2 = 1$$, so the Fokker-Planck equation reads $$\partial_t p = \partial_x(x\,p) + \partial_x^2 p$$.

Start from a Gaussian $$\mathcal{N}(m_0, v_0)$$ and guess that the density stays Gaussian with mean $$m(t)$$ and variance $$v(t)$$. Write $$r = x - m$$. Divide both sides by $$p$$ and use $$\partial_x \log p = -r/v$$. The left side becomes

$$\frac{\partial_t p}{p} = -\frac{\dot v}{2v} + \frac{\dot m}{v}\,r + \frac{\dot v}{2v^2}\,r^2$$

and the right side, after substituting $$x = r + m$$, becomes

$$\frac{\partial_x(x\,p) + \partial_x^2 p}{p} = \Bigl(1 - \frac{1}{v}\Bigr) - \frac{m}{v}\,r + \Bigl(\frac{1}{v^2} - \frac{1}{v}\Bigr) r^2$$

Matching powers of $$r$$ leaves two ordinary differential equations, $$\dot m = -m$$ and $$\dot v = 2 - 2v$$, with solutions

$$m(t) = m_0\,e^{-t}, \qquad v(t) = 1 + (v_0 - 1)\,e^{-2t}$$

As expected, the mean and variance converge to 0 and 1, respectively, regardless of their initial values. Hence, the limiting distribution is $$\mathcal{N}(0,1)$$.

The process in the first animation starts from two peaks, not from a single Gaussian. Can we still solve it exactly? The Fokker-Planck equation is linear in $$p$$, so a mixture of solutions is also a solution. An equal mixture of Gaussians started at $$\pm 1.7$$ with standard deviation $$0.3$$ therefore has a closed-form density at every time. This is how I computed the densities in the first two examples. For the two-dimensional example, I used a mixture of three Gaussians. The figure below compares the analytical solution with the histogram obtained by simulating the SDE.

{% include figure.liquid loading="eager" path="assets/img/blog/fp_simulation_check.svg" alt="Histograms of simulated particles at three times, with the exact density curve closely following each histogram." class="img-fluid rounded" zoomable=true caption="Exact Fokker-Planck solution (curve) against a histogram of 100,000 particles simulated with Euler-Maruyama (time step 0.005). The particles never see the density equation, yet their histogram follows its solution." %}

The histogram follows the exact curve at all three times, as the equation predicts.

## Application to Diffusion Models

### The probability-flow ODE

In the Fokker-Planck equation, the process enters only through its flux. Hence, a different process with the same initial density and the same flux has the same density at every time. Can we use this to construct a deterministic process with the same marginal densities as the SDE? Recall that the flux of a deterministic process is the product of its density and velocity. Using the identity $$\nabla p_t = p_t\,\nabla \log p_t$$ for $$p_t > 0$$, we can express the flux of the SDE in the same form.

$$\mathbf{J}_t = \mathbf{f}\,p_t - \frac{g^2}{2}\,\nabla p_t = \Bigl[\mathbf{f} - \frac{g^2}{2}\,\nabla \log p_t\Bigr]\,p_t$$

The Fokker-Planck equation is now a continuity equation with a single velocity field and no diffusion term. It is also the equation for the density of particles that follow this velocity deterministically:

> **Probability-flow ODE.** Started from $$\mathbf{x}(0) \sim p_0$$, the ODE
>
> $$\frac{d\mathbf{x}}{dt} = \note{amber}{\mathbf{f}(\mathbf{x}, t)}{drift} - \frac{g^2(t)}{2}\,\note{purple}{\nabla \log p_t(\mathbf{x})}{score}$$
>
> has the same marginal density $$p_t$$ as the SDE at every time $$t$$.
{: .block-lemma }

The only unknown is the score $$\nabla \log p_t$$. This is the quantity that a score network, or equivalently a DDPM noise predictor (<span id="cite-ho2020"></span>[Ho et al., 2020](#ref-ho2020)), learns to approximate. With it, we can integrate the ODE from $$T$$ to $$0$$ and turn noise into data. Flow matching (<span id="cite-lipman2023"></span>[Lipman et al., 2023](#ref-lipman2023)) starts from the same continuity equation but learns a velocity field directly, without needing an SDE.

Note that the equivalence holds at the level of the marginal distributions. For the symmetric Gaussian mixture we considered above, a sample starting on the left of the origin stays on the left throughout the ODE trajectory. By symmetry, both the drift and the score are zero at the origin, so a particle placed there never moves. Since two trajectories of an ODE cannot meet, no other trajectory can pass through the origin. In contrast, a random kick can carry a particle across, so an SDE trajectory can cross the origin multiple times. We would observe the same histogram at any given time even though the individual trajectories are quite different.

{% include animation.liquid path="assets/img/blog/fp_sde_vs_ode.webp" still="assets/img/blog/fp_sde_vs_ode-still.webp" alt="Two panels over the same shaded density, with ten particles moving forward in time. Left: jagged SDE paths that cross each other. Right: smooth probability-flow ODE paths that do not cross." caption="Ten trajectories from the same starting points, drawn over the same density \(p_t(x)\) (shading). Filled dots started near \(-1.7\), open dots near \(+1.7\). (a) SDE paths are rough and switch sides. (b) Probability-flow ODE trajectories are smooth and never cross. Both processes have the same density at every time." %}

### The reverse-time SDE

The ODE turns noise into data without any randomness. Can we also run the process backward with noise, as in the original sampler of diffusion models? Let $$\tau = T - t$$ and let $$q_\tau = p_{T-\tau}$$ be the density in reversed time. Reversing time flips the sign of the Fokker-Planck equation:

$$\frac{\partial q_\tau}{\partial \tau} = \nabla \cdot (\mathbf{f}\,q_\tau) - \frac{g^2}{2}\,\Delta q_\tau$$

with $$\mathbf{f}$$ and $$g$$ evaluated at $$t = T - \tau$$. The Laplacian now has the wrong sign: it would sharpen the density, and no noise can do that. We need a term with a positive sign, and we would like the reversed paths to be as rough as the forward ones, so we ask for the same noise strength $$g$$. To obtain it, write $$-\frac{g^2}{2}\Delta q = -g^2\,\Delta q + \frac{g^2}{2}\Delta q$$ and absorb the first part into the drift, using $$\Delta q = \nabla \cdot (q\,\nabla \log q)$$:

$$\frac{\partial q_\tau}{\partial \tau} = -\nabla \cdot \Bigl[\bigl(-\mathbf{f} + g^2\,\nabla \log q_\tau\bigr)\,q_\tau\Bigr] + \frac{g^2}{2}\,\Delta q_\tau$$

This is a Fokker-Planck equation again, so we can read off its SDE:

> **Reverse-time SDE.** Started from $$p_T$$ and run forward in $$\tau$$, the process
>
> $$d\mathbf{x} = \bigl[\note{amber}{-\mathbf{f}(\mathbf{x}, t)}{drift} + g^2(t)\,\note{purple}{\nabla \log p_t(\mathbf{x})}{score}\bigr]\,d\tau + \note{teal}{g(t)\,d\bar{\mathbf{w}}(\tau)}{noise}$$
>
> has marginal density $$p_t$$ at every time $$t = T - \tau$$. Here $$\bar{\mathbf{w}}$$ is a Brownian motion in $$\tau$$.
{: .block-lemma }

You may have seen this equation with the opposite sign in the bracket. Song et al. (2021) use $$dt$$ instead of $$d\tau$$, with time running from $$T$$ to $$0$$. Since $$dt = -d\tau$$, their version reads $$d\mathbf{x} = [\mathbf{f} - g^2\,\nabla\log p_t]\,dt + g\,d\bar{\mathbf{w}}$$ and describes the same process.

The score appears with weight $$g^2$$ here and $$g^2/2$$ in the ODE. The extra half compensates for the noise injected along the way. In fact, we could have asked for any noise strength $$\tilde g \geq 0$$. The same calculation then gives the score the weight $$\frac{1}{2}(g^2 + \tilde g^2)$$, and the marginal densities do not change. Setting $$\tilde g = 0$$ recovers the probability-flow ODE, and $$\tilde g = g$$ gives the reverse-time SDE.

If all these processes have the same marginals, what is special about $$\tilde g = g$$? Our argument matches only the marginals. <span id="cite-anderson1982"></span>[Anderson (1982)](#ref-anderson1982) showed, under regularity conditions, that the SDE with the original noise strength also reproduces the law of the entire time-reversed path. Comparing laws of paths rather than marginals needs different tools, which the post on [path measures](/blog/2026/path-measures-generative-models/) develops.

---

## References

- <span id="ref-ho2020"></span>Ho, J., Jain, A. & Abbeel, P. (2020). Denoising Diffusion Probabilistic Models. [NeurIPS 2020](https://proceedings.neurips.cc/paper/2020/hash/4c5bcfec8584af0d967f1ab10179ca4b-Abstract.html). <a href="#cite-ho2020" class="reversefootnote" role="doc-backlink">↩</a>
- <span id="ref-song2021"></span>Song, Y., Sohl-Dickstein, J., Kingma, D. P., Kumar, A., Ermon, S. & Poole, B. (2021). Score-Based Generative Modeling through Stochastic Differential Equations. [ICLR 2021](https://openreview.net/forum?id=PxTIG12RRHS). <a href="#cite-song2021" class="reversefootnote" role="doc-backlink">↩</a>
- <span id="ref-lipman2023"></span>Lipman, Y., Chen, R. T. Q., Ben-Hamu, H., Nickel, M. & Le, M. (2023). Flow Matching for Generative Modeling. [ICLR 2023](https://openreview.net/forum?id=PqvMRDCJT9t). <a href="#cite-lipman2023" class="reversefootnote" role="doc-backlink">↩</a>
- <span id="ref-lai2025"></span>Lai, C.-H., Song, Y., Kim, D., Mitsufuji, Y. & Ermon, S. (2025). The Principles of Diffusion Models. [arXiv:2510.21890](https://arxiv.org/abs/2510.21890). <a href="#cite-lai2025" class="reversefootnote" role="doc-backlink">↩</a>
- <span id="ref-anderson1982"></span>Anderson, B. D. O. (1982). Reverse-time diffusion equation models. [Stochastic Processes and their Applications, 12(3), 313–326](https://doi.org/10.1016/0304-4149%2882%2990051-5). <a href="#cite-anderson1982" class="reversefootnote" role="doc-backlink">↩</a>
