---
layout: post
title: "Itô Calculus: The Chain Rule for Noisy Paths"
date: 2026-12-29
last_updated: 2026-12-31
description: "Why noise in a differential equation needs its own integral and chain rule. Derived from small random kicks, up to the Fokker-Planck equation."
post_type: tutorial
authors: ["Sungsoo Ahn"]
categories: [generative-modeling]
tags: [ito-calculus, stochastic-differential-equations, fokker-planck, diffusion-models]
toc:
  sidebar: left
related_posts: false
---

<p style="color: #666; font-size: 0.9em; margin-bottom: 1.5em;">
<em>Note: This post is a companion to my post on <a href="/blog/2026/fokker-planck-equation/">the Fokker-Planck equation</a>. It assumes calculus and basic probability, and no prior contact with stochastic calculus.</em>
</p>

## Introduction

Many things move by following a rule while being pushed at random. In a diffusion model, an image shrinks toward zero while noise is added to it, until only noise is left. In a molecular simulation, an atom is pulled by its neighbors and hit all the time by the molecules of the surrounding liquid. Both are described by a **stochastic differential equation**, or SDE: an ordinary differential equation (ODE) with a random term added.

The random term is not a small disturbance that we could leave out. A famous example is a tiny particle floating in water. Under a microscope, it jitters without ever stopping, because water molecules hit it from all sides. No direction is preferred, so its average position does not move, and an equation without randomness would say that nothing happens. But the particle does wander away from its start. <span id="cite-einstein1905"></span>[Einstein (1905)](#ref-einstein1905) computed how far. Along one direction, the average squared distance after a time $$t$$ is

$$\mathbb{E}[x(t)^2] = \frac{k_B T_{\text{w}}}{3\pi\eta r}\;t$$

where $$T_{\text{w}}$$ is the temperature of the water, $$\eta$$ is its viscosity, i.e., how strongly it resists motion, and $$r$$ is the radius of the particle. For a particle one micrometer wide at room temperature, this gives a typical distance of about one micrometer after a second, and about nine micrometers after 100 seconds. We can measure everything in this formula except $$k_B$$, the Boltzmann constant, which connects temperature to the energy of a single molecule. So watching the jitter reveals $$k_B$$, and with it the number of molecules in a given amount of water. Jean Perrin did this experiment a few years later, and it helped to convince the remaining skeptics that atoms exist.

Einstein worked with the density of many particles. In today's language, his particle follows one of the simplest SDEs, and we will recover his formula from it in one line. To do so, we first have to say what an SDE means. This is less obvious than it looks, because the randomness breaks the usual definitions. Itô calculus was built to repair them.

### Two ways to define an ODE

We write an ODE as

$$dx = f(x, t)\,dt$$

In a short time $$dt$$, the point $$x$$ moves by its velocity $$f(x, t)$$ times $$dt$$. There are two ways to make this precise. The first uses a derivative. At every moment, the velocity of the point is $$f$$:

$$\frac{dx}{dt} = f(x(t), t)$$

The second uses an integral. To find where $$x$$ ends up, we add up all the small moves:

$$x(T) = x(0) + \int_0^T f(x(t), t)\,dt$$

The integral is a limit of sums: cut the time into small steps, multiply the length of each step by the velocity during that step, and add up the results. For an ODE, the two definitions say the same thing, so we rarely ask which one we mean.

### An SDE keeps only one of them

An SDE adds a second term:

$$dx = \note{amber}{f(x, t)\,dt}{drift} + \note{teal}{g(x, t)\,dw}{noise}$$

The drift $$f$$ is the velocity from before. The noise comes from **Brownian motion** $$w(t)$$, the path of a point that is pushed at random all the time. It starts at zero. Over a step $$\Delta t$$ it moves by a Gaussian random amount, independent of everything that happened earlier:

$$\Delta w \sim \mathcal{N}(0, \Delta t)$$

The kicks have mean zero, so they prefer no direction, and the coefficient $$g$$ sets their strength.

{% include figure.liquid loading="eager" path="assets/img/blog/ito_sde.svg" alt="Three panels of paths that start at the same point. With drift only, one smooth curve decays to zero. With noise only, several jagged paths spread out around the starting point. With both, jagged paths move toward zero and keep fluctuating around it." class="img-fluid rounded" zoomable=true caption="The two parts of an SDE, for \(f = -2x\) and \(g = 1\), starting from \(x = 2\). (a) Drift alone is an ODE and gives one smooth path. (b) Noise alone gives Brownian motion, shifted to the starting point. Six random paths are shown. (c) With both, the paths fluctuate around the drift curve from (a), which is their average." %}

Can we define the SDE with a derivative, as we did for the ODE? We would need the velocity of the noise, $$dw/dt$$. A kick over a step $$\Delta t$$ has variance $$\Delta t$$, so its typical size is $$\sqrt{\Delta t}$$, and the velocity during the step has typical size

$$\frac{\lvert\Delta w\rvert}{\Delta t} \approx \frac{\sqrt{\Delta t}}{\Delta t} = \frac{1}{\sqrt{\Delta t}}$$

For $$\Delta t = 0.01$$ this is $$10$$, and for $$\Delta t = 0.0001$$ it is $$100$$. The velocity grows without limit as the step shrinks, so $$dw/dt$$ does not exist. Einstein already pointed this out for his particles: the velocity that we read off depends on how often we look.

Randomness alone is not the reason. If we draw one random number $$z$$ and let a point move along $$u(t) = z\,t$$, its path is random, but it has the velocity $$z$$ at every moment. The reason is the size of the kicks. A derivative exists only if the move over a step shrinks as fast as $$\Delta t$$, and $$\sqrt{\Delta t}$$ shrinks more slowly. Brownian motion is not special in this respect. Any random process whose typical kicks shrink more slowly than $$\Delta t$$ has no velocity either.

So the first definition is lost, and an SDE can only mean an integral equation:

$$x(T) = x(0) + \note{amber}{\int_0^T f(x, t)\,dt}{ordinary integral} + \note{teal}{\int_0^T g(x, t)\,dw}{noise integral}$$

The first integral is an ordinary one. The second is new. Instead of small amounts of time $$dt$$, it adds up small kicks $$dw$$, each multiplied by $$g$$. We call it the **noise integral**, and we still have to say what it is.

The obvious idea is to define the noise integral like the ordinary one, as a limit of sums. We will see that this does not work without a change. The value of an ordinary integral does not depend on where in each step we read off the integrand. The value of the noise integral does, and the difference does not go away as the steps shrink. Once we have repaired the integral, we also have to check the familiar rules of calculus again. The result is called **Itô calculus**.

This post first recalls what an ordinary integral is, and shows how its definition fails for noise. It then defines the integral that replaces it, and derives the new chain rule step by step. At the end, we use this rule to answer two questions about diffusion models, and to find the equation for the density of all particles, which is where Einstein started.

## Why We Need a New Calculus

### What an ordinary integral is

To see what goes wrong with the noise integral, we need the precise definition of an ordinary one:

> **Riemann integral.** Cut $$[0, T]$$ into steps $$0 = t_0 < t_1 < \dots < t_n = T$$, and pick any point $$s_k$$ in each step, so that $$t_k \le s_k \le t_{k+1}$$. Then
>
> $$\int_0^T h(t)\,dt = \lim\,\sum_{k=0}^{n-1} h(s_k)\,(t_{k+1} - t_k)$$
>
> where the longest step shrinks to zero. The integral exists only if every choice of the points $$s_k$$ leads to the same limit.
{: .block-definition }

The last sentence is the important one. The definition does not tell us which point to pick. It requires that the choice does not matter. For a continuous function, this is always true. To see why, compare two choices, the start and the end of each step. Take a function $$h$$ that rises from $$h(0) = 0.5$$ to $$h(1) = 1.5$$, and cut $$[0, 1]$$ into $$n$$ steps of length $$\Delta t = 1/n$$. The two sums differ by

$$\begin{aligned} \note{gray}{\sum_k h(t_{k+1})\,\Delta t}{end sum} - \note{gray}{\sum_k h(t_k)\,\Delta t}{start sum} &= \sum_k \bigl[h(t_{k+1}) - h(t_k)\bigr]\,\Delta t \\[2.8em] &= \bigl[h(1) - h(0)\bigr]\,\Delta t = \frac{1}{n} \end{aligned}$$

The values in between cancel, so only the first and the last one are left. The figure draws each term as a teal slab:

{% include figure.liquid loading="eager" path="assets/img/blog/ito_riemann.svg" alt="Left and middle: rectangles under a rising purple curve for 4 and 16 steps, with teal slabs between the start height and the end height of each step. Right: the slabs of each step count stacked into a tower. The towers have heights 1/4, 1/8, 1/16, and 1/32." class="img-fluid rounded" zoomable=true caption="The start sum and the end sum of an ordinary integral. (a), (b) The amber rectangles have the height of \(h\) at the start of each step, and their total area is the start sum. The end sum also contains the teal slabs. (c) The slabs of each step count, stacked on top of each other. The height of a block is the area of its slab, so the height of the stack is the end sum minus the start sum. It shrinks to zero." %}

In (a), the slabs are clearly visible, and the two sums differ by $$1/4$$. In (b), there are four times as many slabs, but each is much smaller, because it is both narrower and lower. Panel (c) collects them for each number of steps. Twice as many steps give half the difference, so in the limit the two sums agree, and both give the area under the curve. We will draw the same kind of stack for the noise integral, and it will look different.

### Does the definition work for noise?

The noise integral adds up kicks instead of time. The natural idea is to keep this definition and replace only the length of each step, $$t_{k+1} - t_k$$, by the kick during that step:

$$\int_0^T h(t)\,dw \;\overset{?}{=}\; \lim\,\sum_{k=0}^{n-1} h(s_k)\,\bigl[w(t_{k+1}) - w(t_k)\bigr]$$

We may again pick any point $$s_k$$ in each step, and we again need every choice to lead to the same limit. Let us test this on two noise integrals. In Example 1, we take $$h = 1$$, so every kick is multiplied by one. In Example 2, we take $$h = w$$, so every kick is multiplied by the current position of the path. Each of them is the solution of a small SDE.

### Example 1: the noise integral of $$dx = dw$$ {#example-1}

The simplest noise integral is $$\int_0^T dw$$, with $$h = 1$$. It belongs to the simplest SDE of all, without drift and with $$g = 1$$, which we start at $$x(0) = 0$$:

$$dx = dw$$

Here, $$h$$ has the same value everywhere in a step, so it does not matter which point we pick. The kicks simply add up:

$$x(T) = \int_0^T dw = w(T)$$

The solution is Brownian motion itself. For this noise integral, the old definition works.

### Example 2: the noise integral of $$dy = x\,dw$$ {#example-2}

Keep the path $$x = w$$ from Example 1, and ask a simple question about it. The square $$x^2$$ measures how far the path has moved from its start. How does it grow? We know the average answer in advance. Since $$x(T)$$ is Gaussian with mean zero and variance $$T$$,

$$\mathbb{E}[x(T)^2] = T$$

Let us check whether ordinary calculus agrees. The chain rule says $$d(x^2) = 2x\,dx$$, and $$dx = dw$$. So $$x^2$$ should be twice the solution $$y$$ of a second SDE, which starts at $$y(0) = 0$$:

$$dy = x\,dw$$

The kicks are no longer multiplied by one. Each kick is multiplied by the current position $$x$$, and this position changes all the time. Since $$x = w$$, the solution is the integral

$$y(T) = \int_0^T w\,dw$$

and ordinary calculus claims that $$x(T)^2 = 2\,y(T)$$.

To find $$y(T)$$, we apply the definition. Cut the time into steps of length $$\Delta t$$. Step $$k$$ starts at position $$w_k$$, receives the kick $$\Delta w_k$$, and ends at $$w_{k+1} = w_k + \Delta w_k$$. We may multiply the kick by the position at any point of the step, so we try its two ends.

First, multiply each kick by the position before it. The kick is independent of everything that happened earlier, including $$w_k$$, so the average of $$2\,y(T)$$ is

$$2\sum_k \mathbb{E}[w_k\,\Delta w_k] = 2\sum_k \mathbb{E}[w_k]\,\mathbb{E}[\Delta w_k] = 0$$

Second, multiply each kick by the position after it, $$w_{k+1}$$. This position already contains the kick, so the kick also multiplies itself, and $$\mathbb{E}[\Delta w_k^2]$$ is its variance, $$\Delta t$$:

$$2\sum_k \mathbb{E}[(w_k + \Delta w_k)\,\Delta w_k] = 2\sum_k \Delta t = 2T$$

Neither result depends on $$\Delta t$$, so the two averages stay different however fine the steps are. The definition allows both choices and requires them to have the same limit. The averages suggest that they do not, and then $$\int_0^T w\,dw$$ does not exist as an ordinary integral. To be sure, we have to look at the sums themselves and not only at their averages, which we do next.

So Example 1 works, and Example 2 is in trouble. The chain rule turned a simple question about $$dx = dw$$ into an integral that has no single value. And neither $$0$$ nor $$2T$$ is the true average, $$T$$.

### Two answers for one integral

Why do the two choices disagree? We stay with Example 2, follow a single path, and compute $$\int_0^T w\,dw$$ by hand, with both choices. They are also known as the left and right Riemann sums:

$$\note{gray}{\sum_k w_k\,\Delta w_k}{start: before the kick} \qquad\qquad \note{gray}{\sum_k w_{k+1}\,\Delta w_k}{end: after the kick}$$

**Four coin flips.** Take four steps of length $$\Delta t = 1$$. To keep the numbers simple, replace each Gaussian kick by a coin flip, $$+1$$ or $$-1$$, which has the same mean and variance. Suppose the flips give $$+1, +1, -1, +1$$. The path then visits the positions $$0, 1, 2, 1, 2$$, and the two sums are

$$\begin{aligned} \text{start} &= 0\cdot(+1) + 1\cdot(+1) + 2\cdot(-1) + 1\cdot(+1) = 0 \\ \text{end} &= 1\cdot(+1) + 2\cdot(+1) + 1\cdot(-1) + 2\cdot(+1) = 4 \end{aligned}$$

The chain rule promised a third value. If $$x^2 = 2\int w\,dw$$, then the integral should be $$\frac{1}{2}w(T)^2 = \frac{1}{2}\cdot 2^2 = 2$$. This lies halfway between the two sums.

**Where the numbers come from.** Why do the two sums differ by exactly four, and why does the ordinary answer lie in the middle? For the first question, look at the two terms of a single step. Their difference is

$$w_{k+1}\,\Delta w_k - w_k\,\Delta w_k = (w_{k+1} - w_k)\,\Delta w_k = \Delta w_k^2$$

We can see this difference by drawing the sums under the path. To have more to look at, continue the same path to 16 flips. In both sums, every step gives a bar that is as wide as the kick. Only the height differs: the start sum uses the position $$w_k$$ at the start of the step, and the end sum uses the position $$w_{k+1}$$ at its end.

{% include figure.liquid loading="eager" path="assets/img/blog/ito_flips.svg" alt="A zigzag path of 16 coin flips from 0 to 4. Amber blocks fill the area under the lower end of each step. One teal square per step lies on top of them, between the two ends of the step, and the path runs along its diagonal." class="img-fluid rounded" zoomable=true caption="The bars of both sums under a path of 16 coin flips, which begins with the four flips from above. In each step, one bar reaches the path at the start of the step, and the other bar at the end. They share the amber part. The teal square is the difference between them. Both of its sides are as long as the kick, so its area is \(\Delta w_k^2\). When the path goes down, the kick is negative, so both bars are subtracted." %}

Take the step with the dark outline. The path climbs from $$w_k = 3$$ to $$w_{k+1} = 4$$. The kick is $$+1$$, so the start sum gets $$3\cdot(+1) = 3$$ and the end sum gets $$4\cdot(+1) = 4$$. The difference is the teal square, $$4 - 3 = 1$$.

In the next step, the path falls back from $$4$$ to $$3$$. Now the start bar is the higher one, but the kick is negative too. The start sum gets $$4\cdot(-1) = -4$$ and the end sum gets $$3\cdot(-1) = -3$$. The difference is again $$-3 - (-4) = 1$$.

So the end sum gains one square in every step, whether the path goes up or down. After 16 steps, the start sum is $$0$$ and the end sum is $$16$$.

For the second question, take the average of the two terms:

$$\tfrac{1}{2}(w_{k+1} + w_k)(w_{k+1} - w_k) = \tfrac{1}{2}\bigl(w_{k+1}^2 - w_k^2\bigr)$$

Now add up all steps. In the average, each $$w_k^2$$ in the middle appears once with a plus and once with a minus, so everything cancels except the last position. What is left is $$\frac{1}{2}w(T)^2$$, the ordinary answer. The two sums lie at equal distances below and above it:

$$\begin{aligned} \text{start} &= \tfrac{1}{2}\,w(T)^2 - \tfrac{1}{2}\sum_k \Delta w_k^2 \\ \text{end} &= \tfrac{1}{2}\,w(T)^2 + \tfrac{1}{2}\sum_k \Delta w_k^2 \end{aligned}$$

In the four coin flips, every squared kick is one, so $$\sum_k\Delta w_k^2 = 4$$. The formulas give $$2 - 2 = 0$$ and $$2 + 2 = 4$$, as we found.

**Finer steps.** The formulas hold for any path and any number of steps. Subtract the first from the second:

$$\text{end} - \text{start} = \sum_k \Delta w_k^2$$

The ordinary integral exists only if this difference goes to zero as the steps get finer. Let us compute it for two paths, with $$T = 1$$ and $$n$$ steps of length $$\Delta t = 1/n$$.

A smooth path, such as $$w(t) = t$$, moves by $$\Delta w_k = 1/n$$ in each step. The $$n$$ squares add up to

$$\sum_k \Delta w_k^2 = n\cdot\left(\frac{1}{n}\right)^2 = \frac{1}{n} \;\longrightarrow\; 0$$

For coin flips, each kick must have variance $$\Delta t = 1/n$$, so its size is $$\Delta w_k = \pm 1/\sqrt{n}$$. The $$n$$ squares add up to

$$\sum_k \Delta w_k^2 = n\cdot\left(\frac{1}{\sqrt{n}}\right)^2 = 1$$

for every $$n$$. In both cases there is one term per step, so twice as many steps give twice as many terms. What differs is how fast each term shrinks. We stack the terms on top of each other, as we did for the ordinary integral:

{% include figure.liquid loading="eager" path="assets/img/blog/ito_survive.svg" alt="Two panels of stacked blocks for 4, 8, 16, and 32 steps. For the smooth path, the stacks have heights 1/4, 1/8, 1/16, and 1/32. For coin flips, every stack has height 1, made of more and thinner blocks." class="img-fluid rounded" zoomable=true caption="The sum \(\sum_k\Delta w_k^2\), which is the difference between the end sum and the start sum. Each stack has \(n\) blocks, one per step, and the height of a block is the value of its term \(\Delta w_k^2\). (a) For the smooth path \(w(t) = t\), the stack shrinks to zero. (b) For coin flips, the stack always has height one." %}

Each block stands for one teal square from the previous figure. Its height shows the area of that square. Compare 4 steps with 8 steps:

- For the **smooth path**, a term shrinks from $$1/16$$ to $$1/64$$, which is four times smaller. Twice as many terms cannot make up for this, and the stack is halved, just as for the ordinary integral.
- For the **coin flips**, a term shrinks from $$1/4$$ to $$1/8$$, which is only two times smaller. Twice as many terms make up for it exactly, and the stack keeps its height.

A Brownian path behaves like the coin flips. Its kicks are Gaussian, so the terms have different sizes, but each is $$\Delta t$$ on average. There are $$T/\Delta t$$ of them, so they add up to $$T$$ on average, however fine the steps are. The next animation shows what this means for the start and end sums themselves:

{% include animation.liquid path="assets/img/blog/ito_two_sums.webp" still="assets/img/blog/ito_two_sums-still.webp" alt="Running totals of the two sums as the number of steps grows from 4 to 4096. For a smooth path, the shaded gap between them closes. For a Brownian path, the gap stays open and widens steadily with time." caption="Running totals of the two sums up to time \(t\), as the steps get finer. (a) If we replace \(w\) by a smooth path, the gap closes and both sums agree. (b) For a Brownian path, the gap never closes. Ordinary calculus would give \(\frac{1}{2}w(t)^2\), which lies halfway between the two curves. Neither sum gives it." %}

For a Brownian path, the start sum and the end sum never meet. On average, they stay a distance $$T$$ apart, and we will see below that this distance becomes exactly $$T$$ along each path. The ordinary definition asks for one limit and finds two, so the symbol $$\int w\,dw$$ has no meaning until we say which point of the step we use.

## The Itô Integral {#ito-integral}

So far, we have tried two choices that the Riemann integral allows, the start and the end of each step, and we have seen that their average gives the ordinary answer. For an ordinary integral, all three have the same limit. For the noise integral, they do not. But as we will see, each of them has a limit of its own. We can therefore still define an integral, as long as we decide once and for all which choice we use. This gives three integrals. The start of the step gives the **Itô integral**, the end gives the **backward Itô integral**, and the average of the two gives the **Stratonovich integral**.

We begin with Itô's choice, the start of each step, $$s_k = t_k$$:

> **Itô integral.** Let $$h(t)$$ be continuous and depend only on information available up to time $$t$$. Then
>
> $$\int_0^T h(t)\,dw = \lim_{n\to\infty}\sum_{k=0}^{n-1}h(t_k)\,\bigl[w(t_{k+1}) - w(t_k)\bigr]$$
>
> where the limit is in probability as the partition $$0 = t_0 < \dots < t_n = T$$ is refined.
{: .block-definition }

Why prefer the start of the step? At that moment, the next kick has not happened yet. This matches how we simulate an SDE: look at the current state, compute $$g$$, and only then draw the noise. It also has a very useful consequence.

**The integral has mean zero.** Each kick is independent of the factor in front of it, so every term of the sum averages to zero. This needs a mild condition, $$\mathbb{E}\int_0^T h^2\,dt < \infty$$. Whenever we take an expectation, the noise term disappears.

### Squared kicks add up to time

In Example 2, the start sum is $$\frac{1}{2}w(T)^2 - \frac{1}{2}\sum_k\Delta w_k^2$$. Its limit is the Itô integral, so we need the limit of the squared kicks. We already know that they add up to $$T$$ on average. Something stronger is true: they add up to $$T$$ along a single random path.

{% include figure.liquid loading="eager" path="assets/img/blog/ito_squares.svg" alt="Stacks of blocks for 8, 32, 128, and 1024 steps. For a smooth path the stacks shrink to nothing. For a Brownian path they stay close to a dashed line at height one." class="img-fluid rounded" zoomable=true caption="The squared steps of one path on \([0,1]\), stacked on top of each other. Each stack cuts the same path into a different number of steps, and each block is one squared step (for 1024 steps, the blocks are too thin to draw). (a) For a smooth path, finer steps make the stack vanish. (b) For a Brownian path, the blocks get thinner, but the stack settles at the elapsed time, one." %}

To see why, write each kick as its standard deviation times a standard Gaussian:

$$\Delta w = \sqrt{\Delta t}\;z, \qquad z \sim \mathcal{N}(0, 1)$$

A squared kick is then $$\Delta t\,z^2$$. It has mean $$\Delta t$$ and variance $$2\,\Delta t^2$$. Up to time $$T$$ there are $$T/\Delta t$$ of them, all independent, so their total has

$$\begin{aligned} \text{mean} &= \frac{T}{\Delta t}\cdot\Delta t = T \\ \text{variance} &= \frac{T}{\Delta t}\cdot 2\,\Delta t^2 = 2T\,\Delta t \;\longrightarrow\; 0 \end{aligned}$$

The variance goes to zero, so the total is no longer random in the limit. The distance between the start sum and the end sum is this total, so it approaches $$T$$, and the two sums cannot have the same limit. A single squared kick is random, but the sum of very many tiny ones is not. This is the law of large numbers at work inside the path. The usual shorthand is

$$dw^2 = dt$$

It does not mean that one squared kick equals $$dt$$. It means that squared kicks, once added up, cannot be told apart from elapsed time. The total is called the **quadratic variation** of the path.

This finishes Example 2. The Itô integral is

$$\int_0^T w\,dw = \note{gray}{\tfrac{1}{2}\,w(T)^2}{ordinary answer} - \note{teal}{\tfrac{1}{2}\,T}{squared kicks}$$

It differs from the ordinary answer by $$\frac{1}{2}T$$. This is not a flaw of the definition. It tells us that the ordinary chain rule, which gave the ordinary answer, needs a correction.

All of this used that a kick over $$\Delta t$$ has variance $$\Delta t$$, and not some other power of the step. [The appendix](#other-scalings) asks what would happen if we changed this.

### The other two choices

The other two integrals appear in papers as well. The backward Itô integral is used when a process runs backward in time, and the Stratonovich integral is common in physics. They differ from the Itô integral only in which value of $$h$$ they use in each step:

<details class="post-toggle" markdown="1">
<summary markdown="span">**Backward Itô integral:** take the end of each step</summary>

> **Backward Itô integral.** Let $$h(t)$$ be a smooth function of $$x(t)$$ and $$t$$, where $$x$$ follows an SDE driven by $$w$$. Then
>
> $$\int_0^T h(t)\,\overleftarrow{dw} = \lim_{n\to\infty}\sum_{k=0}^{n-1}h(t_{k+1})\,\bigl[w(t_{k+1}) - w(t_k)\bigr]$$
>
> where the limit is in probability, as before.
{: .block-definition }

This is the end sum from Example 2, where it gives

$$\int_0^T w\,\overleftarrow{dw} = \tfrac{1}{2}\,w(T)^2 + \tfrac{1}{2}\,T$$

The backward integral is natural when we follow a process in reversed time, because the end of a step is then the point we reach first. The post on [path measures](/blog/2026/path-measures-generative-models/) uses it for this purpose.

</details>

<details class="post-toggle" markdown="1">
<summary markdown="span">**Stratonovich integral:** take the average of the start and the end</summary>

> **Stratonovich integral.** Let $$h(t)$$ be a smooth function of $$x(t)$$ and $$t$$, where $$x$$ follows an SDE driven by $$w$$. Then
>
> $$\int_0^T h(t)\circ dw = \lim_{n\to\infty}\sum_{k=0}^{n-1}\frac{h(t_k) + h(t_{k+1})}{2}\,\Delta w_k$$
>
> where $$\Delta w_k = w(t_{k+1}) - w(t_k)$$ and the limit is in probability, as before.
{: .block-definition }

This is the average of the Itô integral and the backward Itô integral. In Example 2, it gives

$$\int_0^T w\circ dw = \tfrac{1}{2}\,w(T)^2$$

which is the answer of ordinary calculus. This is true in general: the Stratonovich integral obeys the ordinary chain rule. The price is that $$h(t_{k+1})$$ already contains the kick it is multiplied by, so the integral no longer has mean zero. In Example 2, its mean is $$\frac{1}{2}T$$. The correction does not go away. We can only choose whether it appears in the chain rule or in the expectation.

</details>

In standard diffusion models, $$g$$ depends only on time, and all three integrals give the same SDE. The choice matters as soon as we follow a function of $$x$$, such as $$x^2$$ or a log-probability, because the kicks are then multiplied by something that moves with the path.

## Itô's Lemma {#itos-lemma}

The Itô integral repairs the integral. We still have to repair the chain rule. The question is the same as before: if $$x$$ follows an SDE, how does a function $$\varphi(x)$$ change over time?

We answer it in three moves. Write the total change of $$\varphi$$ as a sum of small changes, one per step. Work out one small change. Then add them all up, so that the sums become integrals.

### First, a quadratic function

Return to $$dx = dw$$ with $$x(0) = 0$$, so that $$x = w$$. In Example 2, we asked about $$x^2$$. We now take any quadratic function,

$$\varphi(x) = a x^2 + b x + c$$

because the coefficients $$a$$, $$b$$, and $$c$$ will show us which part of the function causes the correction.

**The total change is a sum.** We can write the change of $$\varphi$$ from the start to the end as the sum of its changes over all steps, because the values in between cancel:

$$\varphi(w(T)) - \varphi(0) = \sum_k \bigl[\varphi(w_{k+1}) - \varphi(w_k)\bigr]$$

**One step.** The step ends at $$w_{k+1} = w_k + \Delta w_k$$. Insert this and multiply out the square:

$$\begin{aligned} \varphi(w_{k+1}) - \varphi(w_k) &= a\,(w_k + \Delta w_k)^2 + b\,(w_k + \Delta w_k) + c - \bigl(a w_k^2 + b w_k + c\bigr) \\ &= \note{amber}{(2a w_k + b)\,\Delta w_k}{slope part} + \note{teal}{a\,\Delta w_k^2}{squared kick} \end{aligned}$$

The factor $$2a w_k + b$$ is the slope $$\varphi'(w_k)$$ at the start of the step. The constant $$c$$ is gone, because it does not change. The linear part $$bx$$ appears only in the slope. The squared kick comes from $$ax^2$$ alone.

The two parts behave very differently when the path goes back and forth. Suppose it moves from 3 to 4 and back to 3, as in the coin flips above:

$$\begin{aligned} \text{up, } 3 \to 4: &\quad (6a + b)\cdot(+1) + a = 7a + b \\ \text{down, } 4 \to 3: &\quad (8a + b)\cdot(-1) + a = -7a - b \end{aligned}$$

In total, $$\varphi$$ does not change, as it should be. But look at the two parts separately. The slope parts give $$(6a + b) - (8a + b) = -2a$$, and the squared kicks give $$a + a = 2a$$. The linear part cancels itself, and the squared kicks have the same sign in both directions. So they pile up in every step, whichever way the path moves. The slope parts have no preferred sign, and their sum averages to zero over many paths.

**Add up all steps.** The total change splits into two sums:

$$\varphi(w(T)) - \varphi(0) = \shade{amber}{\sum_k (2a w_k + b)\,\Delta w_k} + \shade{teal}{a\sum_k \Delta w_k^2}$$

Now refine the steps. The first sum multiplies each kick by the slope before it, so it becomes an Itô integral. The second is $$a$$ times the sum of the squared kicks. In the previous section, we saw that this sum becomes the elapsed time $$T$$. Together,

$$\varphi(w(T)) - \varphi(0) = \shade{amber}{\int_0^T (2a w + b)\,dw} + \shade{teal}{a\,T}$$

The figure draws this equation for $$\varphi(x) = 2x^2 + x + 1$$, i.e., $$a = 2$$ and $$b = c = 1$$:

{% include figure.liquid loading="eager" path="assets/img/blog/ito_split.svg" alt="Three plots joined by an equals sign and a plus sign. Left: a jagged purple curve that ends above one. Middle: a jagged amber curve with the same jumps that ends below zero. Right: a nearly straight teal line rising from zero to two." class="img-fluid rounded" zoomable=true caption="The change of \(\varphi(x) = 2x^2 + x + 1\) along one Brownian path, with 4,000 steps. The horizontal axis is time, and each curve is the running total up to that time. Left: the total change of \(\varphi\). Middle: the slope parts, with \(\varphi'(w_k) = 4w_k + 1\). Right: the squared kicks, each multiplied by \(a = 2\)." %}

At every time, the left curve is the sum of the other two. At $$t = 1$$, for example, $$1.24 = -0.73 + 1.97$$. The middle curve has all the jumps of the left one, and it can end below zero. The right curve hardly looks random at all. It grows like $$a\,t = 2t$$, because squared kicks add up to time.

The ordinary chain rule keeps only the first sum. The second one, $$a\,T$$, is the term that was missing. For a straight line, $$a = 0$$, and there is no correction. So the correction comes from the curvature of $$\varphi$$, and the slope $$b$$ and the constant $$c$$ have no part in it. Written for a short time $$dt$$, the corrected rule is

$$d\varphi = \varphi'(x)\,dx + a\,dt$$

This also completes Example 2. With $$a = 1$$ and $$b = c = 0$$, it says $$w(T)^2 = 2\int_0^T w\,dw + T$$. The Itô integral has mean zero, so the average is now $$\mathbb{E}[w(T)^2] = T$$, as it should be.

### Any smooth function

The same three moves work for any smooth function $$\varphi$$. We stay with $$dx = dw$$ for now.

**The total change is a sum.** As before, the values in between cancel:

$$\varphi(x(T)) - \varphi(x(0)) = \sum_k \bigl[\varphi(x_{k+1}) - \varphi(x_k)\bigr]$$

**One step.** We cannot multiply out a general function, but we can use its Taylor expansion around the start of the step:

$$\varphi(x_{k+1}) - \varphi(x_k) \approx \note{amber}{\varphi'(x_k)\,\Delta x_k}{first order} + \note{teal}{\tfrac{1}{2}\,\varphi''(x_k)\,\Delta x_k^2}{second order}$$

The first-order part is the change along the tangent line. The second-order part is there because the curve bends away from its tangent. For the quadratic function, $$\varphi' = 2ax + b$$ and $$\frac{1}{2}\varphi'' = a$$, so these are the two terms from above, and the expansion is exact.

**What cancels.** For a small kick, the second-order part is much smaller than the first-order part. To see why we still have to keep it, we compare a kick to the right with a kick to the left, which are equally likely. Take $$\varphi = x^2$$, the case $$a = 1$$ and $$b = c = 0$$, and let the position start at $$x_k = 1$$. A point on the graph shows the position $$x$$ on the horizontal axis and its square $$\varphi(x)$$ as the height. There are three points to look at:

- **Start:** the position is 1, and the height is $$\varphi(1) = 1^2 = 1$$.
- **After a right kick,** $$\Delta x_k = +1$$: the position is 2, and the height is $$\varphi(2) = 2^2 = 4$$.
- **After a left kick,** $$\Delta x_k = -1$$: the position is 0, and the height is $$\varphi(0) = 0^2 = 0$$.

So the right kick changes the height by $$4 - 1 = 3$$, and the left kick by $$0 - 1 = -1$$. Now split each change into its two parts. At the start, the slope is $$\varphi'(1) = 2$$, so the first-order part is $$2\,\Delta x_k$$. With $$\varphi'' = 2$$, the second-order part is $$\tfrac{1}{2}\cdot 2\,\Delta x_k^2 = \Delta x_k^2$$:

$$\begin{aligned}
\text{right:}\quad \varphi(2) - \varphi(1) &= \phantom{-}3 = \note{amber}{2\cdot(+1)}{first order: $+2$} + \note{teal}{(+1)^2}{second order: $+1$} \\[2.8em]
\text{left:}\quad \varphi(0) - \varphi(1) &= -1 = \note{amber}{2\cdot(-1)}{first order: $-2$} + \note{teal}{(-1)^2}{second order: $+1$}
\end{aligned}$$

{% include figure.liquid loading="eager" path="assets/img/blog/ito_step.svg" alt="Left: the curve x squared, with position on the horizontal axis and height on the vertical axis, and its tangent at position one. A right kick raises the height by two along the tangent and one more to the curve, from one to four. A left kick lowers it by two along the tangent and raises it by one to the curve, from one to zero. Right: the two first-order arrows point in opposite directions and sum to zero. The two second-order arrows both point up and sum to two." class="img-fluid rounded" zoomable=true caption="(a) The dark dot is the start, at position 1 and height 1. The open dots are the two possible results of the kick. Each arrow is a change in height: amber along the tangent line (first order), teal from the tangent to the curve (second order). (b) The same four arrows, sorted by order. The first-order arrows are equally long and point in opposite directions, so they cancel. The second-order arrows both point up, so they add." %}

Add the two kicks. The first-order parts cancel, $$2 - 2 = 0$$. The second-order parts do not, $$1 + 1 = 2$$. The reason is visible in the formula: $$\Delta x_k$$ changes sign with the direction of the kick, and $$\Delta x_k^2$$ does not.

**What is left on average.** We wanted to know why $$x^2$$ grows on average, so we ask for the average height after the kick. Draw a line from the left result to the right result. The two are equally likely, so the average height is the height at the middle of this line, right above the start:

{% include figure.liquid loading="eager" path="assets/img/blog/ito_midpoint.svg" alt="Two plots of height against position. Left: a line connects height minus one at position zero with height three at position two, and its midpoint is the starting point at height one. Right: arrows lift both ends by one onto the curve, to heights zero and four. The midpoint of the new line is at height two, one above the starting point." class="img-fluid rounded" zoomable=true caption="Open dots: the heights after a left and a right kick. Diamond: the middle of the line that connects them, which is their average height. (a) If we count only the first-order part, the kicks end on the tangent, at heights \(1 - 2 = -1\) and \(1 + 2 = 3\). The average is 1, the same as the start. (b) The second-order part adds 1 to both heights, which puts them on the curve, at 0 and 4. The average also rises by 1, to 2." %}

In (a), we count only the first-order part. From height 1, the right kick leads to $$1 + 2 = 3$$ and the left kick to $$1 - 2 = -1$$. Their average is $$\frac{-1+3}{2} = 1$$, which is the height we started from. This is the cancellation again.

In (b), we also count the second-order part, which adds 1 to each height. The kicks now end at their true heights, $$3 + 1 = 4 = \varphi(2)$$ and $$-1 + 1 = 0 = \varphi(0)$$. Their average is $$\frac{0+4}{2} = 2$$. So a kick raises the height by $$2 - 1 = 1$$ on average, and this is exactly the second-order part $$\tfrac{1}{2}\varphi''\,\Delta x_k^2$$.

Along a path, only one of the two kicks happens in each step, so the first-order parts do not cancel exactly. They cancel on average. Their sum goes up and down at random, while the second-order parts of a curve that bends upward add up steadily.

**Add up all steps.** With $$\Delta x_k = \Delta w_k$$, the two parts give two sums again:

$$\note{amber}{\sum_k \varphi'(x_k)\,\Delta w_k}{$\to\int_0^T \varphi'(x)\,dw$} \;+\; \note{teal}{\frac{1}{2}\sum_k \varphi''(x_k)\,\Delta w_k^2}{$\to\frac{1}{2}\int_0^T \varphi''(x)\,dt$}$$

The first sum evaluates $$\varphi'$$ at the start of each step, so it becomes an Itô integral. The second sum is a sum of squared kicks, each multiplied by $$\varphi''$$. During a short stretch of time, $$\varphi''$$ hardly changes, and the squared kicks add up to the length of that stretch. So $$\Delta w_k^2$$ can be replaced by $$\Delta t$$, and the sum becomes an ordinary integral over time. In the limit,

$$\varphi(x(T)) - \varphi(x(0)) = \shade{amber}{\int_0^T \varphi'(x)\,dw} + \shade{teal}{\frac{1}{2}\int_0^T \varphi''(x)\,dt}$$

Why can we stop at the second term? The next Taylor term contains $$\Delta w_k^3$$, which has size $$\Delta t^{3/2}$$. There are $$T/\Delta t$$ steps, so all of these terms together are at most of order $$\sqrt{\Delta t}$$, and they vanish. For a smooth path, $$\Delta x_k$$ itself has size $$\Delta t$$, so already the second term vanishes. This is why ordinary calculus never sees it.

### Adding the drift

Now let $$x$$ follow the full SDE, $$dx = f\,dt + g\,dw$$. Only the size of one step changes:

$$\Delta x_k \approx f\,\Delta t + g\,\Delta w_k$$

In the first-order part, we simply insert this. In the second-order part, we need its square:

$$\Delta x_k^2 \approx \note{teal}{g^2\,\Delta w_k^2}{size $\Delta t$} + \note{gray}{2fg\,\Delta t\,\Delta w_k}{size $\Delta t^{3/2}$} + \note{gray}{f^2\,\Delta t^2}{size $\Delta t^2$}$$

Anything smaller than $$\Delta t$$ vanishes when we add up the steps, so only the first term survives. One step then changes $$\varphi$$ by

$$\varphi(x_{k+1}) - \varphi(x_k) \approx \note{amber}{\varphi' f\,\Delta t + \varphi' g\,\Delta w_k}{first order} + \note{teal}{\tfrac{1}{2}\,\varphi''\,g^2\,\Delta w_k^2}{second order}$$

A single squared kick is still random. Only when we add up all steps do the squared kicks turn into elapsed time, exactly as before, and the second-order part becomes $$\frac{1}{2}\int\varphi''\,g^2\,dt$$. If $$\varphi$$ also depends directly on time, it gains the ordinary term $$\frac{\partial\varphi}{\partial t}\,\Delta t$$ in each step. We write the result for a short time $$dt$$:

> **Itô's lemma in one dimension.** For $$dx = f\,dt + g\,dw$$ and a smooth function $$\varphi(x, t)$$,
>
> $$d\varphi = \Bigl(\frac{\partial\varphi}{\partial t} + f\,\varphi' + \note{teal}{\frac{g^2}{2}\,\varphi''}{new term}\Bigr)dt + g\,\varphi'\,dw$$
{: .block-lemma }

Without the new term, this is the ordinary chain rule. Like an SDE, the formula is short for an equation between integrals, and its last term is an Itô integral. If you forget it, expand $$\varphi$$ to second order and replace $$dw^2$$ by $$dt$$.

Our derivation is heuristic. A proof must control the remainders and show in what sense the sums converge; see <span id="cite-oksendal2003"></span>[Øksendal (2003)](#ref-oksendal2003).

### The correction along one path

The new term is easy to miss in a single step, but not over many steps. Take $$dx = dw$$ again, with $$\varphi = e^x$$. All derivatives of $$e^x$$ are $$e^x$$, so the lemma says

$$d(e^w) = e^w\,dw + \tfrac{1}{2}\,e^w\,dt$$

We can add up the first-order parts $$e^{w_k}\,\Delta w_k$$ alone, as the ordinary chain rule suggests, and compare the total with the true value:

{% include figure.liquid loading="eager" path="assets/img/blog/ito_gap.svg" alt="A jagged purple curve showing the true value and a jagged amber curve below it showing the sum of first-order parts. The shaded gap between them widens with time. White dots with teal outlines lie on the purple curve." class="img-fluid rounded" zoomable=true caption="One path of \(e^{w(t)}\), with 4,000 steps. Adding up only the first-order parts (amber) falls behind the true value (purple). The gap is the sum of the second-order parts. Adding the new term from Itô's lemma to the amber curve gives the white dots, which lie on the purple curve." %}

The amber curve repeats every jolt of the purple one, because the noise term is correct. What it misses is a slow, steady gain. In one step, a kick of size $$\sqrt{\Delta t}$$ hides a correction of size $$\Delta t$$. Over many steps, the kicks largely cancel and the corrections do not.

## More Than One Dimension

In a diffusion model, $$\mathbf{x}$$ has many coordinates, and each one receives its own independent noise. The curve can bend along each coordinate, so there is one new term per coordinate, and we add them:

$$\frac{g^2}{2}\sum_{i=1}^{D}\frac{\partial^2\varphi}{\partial x_i^2} = \frac{g^2}{2}\,\nabla^2\varphi$$

The sum of second derivatives $$\nabla^2\varphi$$ is the **Laplacian**. (The Fokker-Planck post writes it as $$\Delta\varphi$$. Here, $$\Delta$$ already stands for a small step.)

What happened to the mixed derivatives $$\partial_i\partial_j\varphi$$? They multiply the product of two different kicks, $$\Delta w_i\,\Delta w_j$$, which averages to zero when $$i \neq j$$. This alone is not enough to drop them, since a single kick $$\Delta w_i$$ also averages to zero, and we keep it as the noise term. The difference is their size. The product has variance $$\Delta t^2$$, so the variance of its sum over $$T/\Delta t$$ steps is $$T\,\Delta t$$, which vanishes. A single kick has variance $$\Delta t$$, so the variance of its sum is $$T$$, which does not. In shorthand, $$dw_i\,dw_j = \delta_{ij}\,dt$$, where $$\delta_{ij}$$ is one if $$i=j$$ and zero otherwise.

So the Laplacian is all that is left of the second derivatives. It answers a simple question: is the average over nearby points higher or lower than the value here?

{% include figure.liquid loading="eager" path="assets/img/blog/ito_surfaces.webp" alt="Three translucent surfaces, each with a dark center point and eight points around it. On the bowl all eight are higher and an arrow points up. On the saddle two are higher, two are lower, and four are level. On the hill all eight are lower and an arrow points down." class="img-fluid rounded" zoomable=true caption="Eight equally likely kicks of the same length from the dark center point. Teal points are higher than the center, red points are lower, and purple points are level with it. The arrow goes from the center to the average height of the eight points. (a) A bowl curves up in both directions. (b) On this saddle, \(x^2 - y^2\), the two curvatures cancel. (c) A hill curves down in both directions." %}

On the bowl, the average is higher, and on the hill, it is lower. On the saddle, one direction curves up and the other curves down by the same amount. A single kick can still change the height, but the average change is zero. If one of the two curvatures were stronger, it would decide the sign of the average.

With the gradient in place of the slope and the Laplacian in place of the second derivative, the lemma becomes

> **Itô's lemma.** For $$d\mathbf{x} = \mathbf{f}(\mathbf{x},t)\,dt + g(t)\,d\mathbf{w}$$ in $$\mathbb{R}^D$$ and a smooth function $$\varphi(\mathbf{x}, t)$$,
>
> $$d\varphi = \Bigl(\frac{\partial\varphi}{\partial t} + \mathbf{f}\cdot\nabla\varphi + \note{teal}{\frac{g^2}{2}\,\nabla^2\varphi}{new term}\Bigr)dt + g\,\nabla\varphi\cdot d\mathbf{w}$$
{: .block-lemma }

The integral of a dot product, $$\int g\,\nabla\varphi\cdot d\mathbf{w}$$, is the sum of one Itô integral per coordinate, so it has mean zero as before.

We can watch the new term at work. Place beads at the bottom of a bowl and kick them at random in the horizontal plane, without any drift. The beads stay on the surface, and the height of the bowl at $$\mathbf{x}$$ is $$\varphi = \lVert\mathbf{x}\rVert^2$$. Its Laplacian in the plane is $$\nabla^2\varphi = 4$$. With $$\mathbf{f} = \mathbf{0}$$ and $$g = 1$$, the lemma says that the mean height grows at rate $$\frac{1}{2}\cdot 4 = 2$$:

{% include animation.liquid path="assets/img/blog/ito_bowl.webp" still="assets/img/blog/ito_bowl-still.webp" alt="Left: 150 beads start at the bottom of a translucent bowl and spread out, while an amber ring marking their mean height climbs the wall. Right: the mean height grows close to the dashed line 2t, away from a flat dotted line at zero." caption="150 beads in a bowl, kicked at random in the horizontal plane. The amber ring marks their mean height, which is also plotted on the right. It follows the prediction \(2t\) from Itô's lemma (dashed). Without the curvature term, the prediction would be zero (dotted). No kick prefers a direction, but every direction leads up." %}

## Using the Lemma

Most uses follow the same recipe: pick a function $$\varphi$$, apply the lemma, and take the expectation. What remains is an ordinary differential equation. Two short examples show how much this gives us in diffusion models.

### Why the variance is preserved

A common forward process in diffusion models is called the variance-preserving SDE (<span id="cite-song2021"></span>[Song et al., 2021](#ref-song2021)):

$$d\mathbf{x} = -\tfrac{1}{2}\beta(t)\,\mathbf{x}\,dt + \sqrt{\beta(t)}\,d\mathbf{w}$$

The drift shrinks the sample and the noise spreads it out. Why do the two balance exactly? The size of a sample is measured by its squared norm, so take $$\varphi = \lVert\mathbf{x}\rVert^2$$, with $$\nabla\varphi = 2\mathbf{x}$$ and $$\nabla^2\varphi = 2D$$. The lemma gives

$$d\,\lVert\mathbf{x}\rVert^2 = \beta\,\bigl(\note{amber}{-\lVert\mathbf{x}\rVert^2}{drift shrinks} + \note{teal}{D}{noise grows}\bigr)\,dt + 2\sqrt{\beta}\;\mathbf{x}\cdot d\mathbf{w}$$

Let $$m(t) = \mathbb{E}\lVert\mathbf{x}\rVert^2/D$$ be the mean square per coordinate. The last term averages to zero, which leaves

$$\frac{dm}{dt} = \beta(t)\,(1 - m)$$

If the data are normalized so that $$m(0) = 1$$, then $$m$$ stays at one for all time. If not, $$m$$ approaches one. The ordinary chain rule would miss the $$D$$, and it would predict that the samples shrink to zero.

The mean square is the same as the variance only if the mean is zero. This is why the data are usually centered as well. The noise does not move the mean, and the drift only shrinks it, so a mean of zero stays zero. In this case, $$m$$ is the variance, averaged over the coordinates.

### Why fine detail disappears first

When a diffusion model generates an image, the coarse shapes appear first and the fine details last. Can we see why from the noise alone? Let a particle start at a random position $$x(0)$$ and receive only noise, $$dx = dw$$. Take a wave $$\varphi = \cos(kx)$$, where a larger $$k$$ means a finer pattern. Its curvature is $$\varphi'' = -k^2\cos(kx)$$, which is again the same wave. The lemma, averaged, gives

$$\frac{d}{dt}\,\mathbb{E}[\cos(kx)] = -\frac{k^2}{2}\,\mathbb{E}[\cos(kx)]$$

so every wave decays exponentially:

$$\mathbb{E}[\cos(kx(t))] = e^{-k^2t/2}\;\mathbb{E}[\cos(kx(0))]$$

{% include figure.liquid loading="eager" path="assets/img/blog/ito_detail.svg" alt="A density at three times. At time zero it has two broad bumps covered in fine ripples. At time 0.045 the ripples are gone but the two bumps remain. At time 1 the bumps have merged into one broad shape." class="img-fluid rounded" zoomable=true caption="The exact density of \(x\) when only noise acts. It starts as two broad bumps covered with ripples of frequency \(k = 14\). At \(t = 0.045\), the ripples have shrunk to less than 3% of their height, while the bumps are still clearly separate. At \(t = 1\), the bumps have merged too." %}

Doubling $$k$$ makes the decay four times faster. Each average is an integral against the density of $$x$$, i.e., $$\mathbb{E}[\cos(kx)] = \int p(x)\cos(kx)\,dx$$, and the same calculation works for $$\sin(kx)$$. These are the Fourier coefficients of the density, so the noise removes the fine waves in the density long before the coarse ones. Narrow features of the data distribution are erased early, and broad ones survive much longer. When a diffusion model runs in reverse, the order flips: the coarse structure appears first and the fine structure last.

## From One Function to the Whole Density {#fokker-planck}

In both examples, we chose one function and learned one number about the distribution. Can we find the whole density in this way? We could, if we knew the average of every function. The average of a narrow bump around a point, for example, tells us how much probability is near this point. So we repeat the recipe, but we do not choose $$\varphi$$.

### The generator

What did the two examples have in common? We applied Itô's lemma, and the noise term disappeared when we took the average. What remained was the average of the $$dt$$ part. Since we need this part for every $$\varphi$$, we give it a name:

> **Generator.** The generator $$\mathcal{L}_t$$ of the SDE $$d\mathbf{x} = \mathbf{f}(\mathbf{x},t)\,dt + g(t)\,d\mathbf{w}$$ turns a smooth function $$\varphi(\mathbf{x})$$ into the function
>
> $$(\mathcal{L}_t\varphi)(\mathbf{x}) = \note{amber}{\mathbf{f}(\mathbf{x},t)\cdot\nabla\varphi(\mathbf{x})}{drift} + \note{teal}{\frac{g^2(t)}{2}\,\nabla^2\varphi(\mathbf{x})}{kicks}$$
{: .block-definition }

The value $$(\mathcal{L}_t\varphi)(\mathbf{x})$$ is the average rate at which $$\varphi$$ changes for a particle that is at $$\mathbf{x}$$ right now. The first term is the drift moving along the slope of $$\varphi$$. The second is the correction from the kicks, which feel only the curvature. With this name, Itô's lemma is

$$d\varphi = \mathcal{L}_t\varphi\,dt + g\,\nabla\varphi\cdot d\mathbf{w}$$

and its average, for every $$\varphi$$, is

$$\frac{d}{dt}\,\mathbb{E}\bigl[\varphi(\mathbf{x}(t))\bigr] = \mathbb{E}\bigl[(\mathcal{L}_t\varphi)(\mathbf{x}(t))\bigr]$$

Our examples were two cases of this equation. For the variance-preserving SDE, we computed $$\mathcal{L}_t\lVert\mathbf{x}\rVert^2 = \beta\,(D - \lVert\mathbf{x}\rVert^2)$$. For pure noise, we computed $$\mathcal{L}\cos(kx) = -\frac{k^2}{2}\cos(kx)$$.

Einstein's formula from the introduction is a third case. His particle has no drift, so $$dx = g\,dw$$ with a constant $$g$$. For $$\varphi = x^2$$, the generator gives $$\mathcal{L}x^2 = \frac{g^2}{2}\cdot 2 = g^2$$. A particle that starts at zero therefore has $$\mathbb{E}[x(t)^2] = g^2\,t$$. The mean squared distance grows in proportion to time, and it is there only because of the new term in Itô's lemma. The physics of the water enters through the noise strength, $$g^2 = k_B T_{\text{w}}/(3\pi\eta r)$$.

### Moving the generator onto the density

We now know how the average of every $$\varphi$$ changes, and we want to turn this into an equation for the density $$p_t$$ of $$\mathbf{x}(t)$$. Both averages in $$\frac{d}{dt}\,\mathbb{E}[\varphi] = \mathbb{E}[\mathcal{L}_t\varphi]$$ are taken over this density, so we write them as integrals:

$$\int \varphi\,\frac{\partial p_t}{\partial t}\,d\mathbf{x} = \int (\mathcal{L}_t\varphi)\,p_t\,d\mathbf{x}$$

The left side contains the rate of change of the density, which is what we want to know. On the right side, however, the derivatives act on $$\varphi$$. To compare the two sides, we have to move them onto $$p_t$$.

For vectors, we know how to do this. If a matrix $$A$$ acts on the first vector of a dot product, we can let its transpose act on the second one instead, $$(A\boldsymbol{\varphi})\cdot\mathbf{p} = \boldsymbol{\varphi}\cdot(A^\top\mathbf{p})$$. The integral of a product is the dot product of two functions, and the generator plays the role of the matrix. Its transpose is called the **adjoint** $$\mathcal{L}_t^*$$, and it is defined by

$$\int (\mathcal{L}_t\varphi)\,p\,d\mathbf{x} = \int \varphi\,(\mathcal{L}_t^*p)\,d\mathbf{x}$$

To find it, integrate by parts. We take functions $$\varphi$$ that are zero outside a bounded region, so there are no boundary terms. The drift term has one derivative, so it changes sign once. The noise term has two, so it changes sign twice:

$$\begin{aligned} \int (\mathbf{f}\cdot\nabla\varphi)\,p\,d\mathbf{x} &= -\int \varphi\;\nabla\cdot(\mathbf{f}\,p)\,d\mathbf{x} \\ \int \frac{g^2}{2}\,(\nabla^2\varphi)\,p\,d\mathbf{x} &= \int \varphi\;\frac{g^2}{2}\,\nabla^2 p\,d\mathbf{x} \end{aligned}$$

Here, $$\nabla\cdot$$ is the divergence, the sum of the derivatives of each component along its own coordinate. Adding the two lines gives

$$\mathcal{L}_t^*p = \shade{amber}{-\nabla\cdot(\mathbf{f}\,p)} + \shade{teal}{\frac{g^2}{2}\,\nabla^2 p}$$

Why should the two sides agree in the first place? The definition says that we can either change the function or change the density. To see that these are two ways to compute one number, we go back to a small but finite time step $$\tau$$. Let $$k(y\mid x)$$ be the probability density that a particle at $$x$$ moves to $$y$$ during this step. The average of $$\varphi$$ after the step is a sum over all pairs of positions,

$$\mathbb{E}[\varphi] = \iint p(x)\,k(y\mid x)\,\varphi(y)\,dx\,dy$$

We can think of the integrand as a table with one column for each $$x$$ and one row for each $$y$$. The figure shows it for the SDE $$dx = -x\,dt + \sqrt{2}\,dw$$, a density $$p$$ with two peaks, and a bump $$\varphi$$ centered at $$0.9$$:

{% include figure.liquid loading="eager" path="assets/img/blog/ito_adjoint.svg" alt="A purple blob on a square with the position now on the horizontal axis and the position a moment later on the vertical axis. Above it, the column sums form a bump that has moved slightly to the right of the gray curve. At its right, the row sums form a bump that has moved slightly down from the gray curve." class="img-fluid rounded" zoomable=true caption="One table, summed in two ways, for a step of length \(\tau = 0.1\). The color shows \(p(x)\,k(y\mid x)\,\varphi(y)\). The dark curves are (a) the sum of each column and (b) the sum of each row. The gray curve is the product \(p\,\varphi\) before the step, which is the same in both. Blue is what the step adds, and red is what it removes. The second peak of \(p\), at negative positions, hardly appears because \(\varphi\) is almost zero there." %}

In (a), we add up each column. This gives $$p(x)$$ times the average of $$\varphi$$ after the step for a particle that starts at $$x$$, so the density stays as it is and the function changes. For a small step, the function changes by $$\tau\,\mathcal{L}\varphi$$, and the difference from the gray curve is about $$\tau\,p\,(\mathcal{L}\varphi)$$. In (b), we add up each row. This gives $$\varphi(y)$$ times the density of the particles that arrive at $$y$$, so the function stays as it is and the density changes. The difference is now about $$\tau\,\varphi\,(\mathcal{L}^*p)$$.

The two differences look different, but the sum over all columns and the sum over all rows are both the sum of the whole table. The average of $$\varphi$$ increases from $$0.353$$ to $$0.374$$ in both cases. If we divide the increase by $$\tau$$ and let $$\tau$$ go to zero, both sides of the definition become the rate at which the average grows, which is $$0.31$$ in this example. The generator describes the change of functions, and its adjoint describes the change of densities.

### The Fokker-Planck equation

Insert the adjoint and bring both integrals to one side:

$$\int \varphi\,\Bigl[\frac{\partial p_t}{\partial t} - \mathcal{L}_t^*p_t\Bigr]\,d\mathbf{x} = 0$$

This holds for every $$\varphi$$, and here it matters that we did not choose one. If the bracket were positive around some point, a narrow bump at this point would give a positive integral. So the bracket must be zero everywhere:

> **Fokker-Planck equation.** The density $$p_t$$ of the SDE $$d\mathbf{x} = \mathbf{f}(\mathbf{x},t)\,dt + g(t)\,d\mathbf{w}$$ satisfies
>
> $$\frac{\partial p_t}{\partial t} = \mathcal{L}_t^*p_t = \note{amber}{-\nabla\cdot(\mathbf{f}\,p_t)}{transport by drift} + \note{teal}{\frac{g^2}{2}\,\nabla^2 p_t}{spreading by noise}$$
{: .block-lemma }

The curvature term of Itô's lemma has become the spreading of the density. We assumed that the SDE has a density that is smooth enough to differentiate, and that $$\mathbf{f}$$ and $$g$$ are bounded wherever $$\varphi$$ is not zero, so that the noise term has mean zero. If the density is not smooth, we can stop before the integration by parts. The equation with $$\mathcal{L}_t\varphi$$ never differentiates $$p_t$$, and it is called the **weak form** of the Fokker-Planck equation.

For Einstein's particle, there is no drift, and the equation becomes

$$\frac{\partial p_t}{\partial t} = \frac{g^2}{2}\,\frac{\partial^2 p_t}{\partial x^2}$$

This is the diffusion equation, which also describes how a drop of ink spreads in water. Einstein derived it in 1905 and read off the mean squared distance from its solution. We went the other way, from the path of one particle to the density of all of them.

The post on [the Fokker-Planck equation](/blog/2026/fokker-planck-equation/) derives the same equation without Itô calculus, by counting the particles that cross a point. It then uses the equation to obtain the probability-flow ODE and the reverse-time SDE of diffusion models.

## Appendix: What If the Kicks Scaled Differently? {#other-scalings}

One choice from the introduction has carried the whole post: a kick over a step $$\Delta t$$ has variance $$\Delta t$$. Because of it, the squared kicks add up to $$T$$ for any number of steps, and this total is the new term in Itô's lemma. But why this variance? To find out, we replace Brownian motion, which is also called the **Wiener process**, by a new random process $$u(t)$$ whose kicks scale differently with the step.

### Independent kicks allow only one scaling

Two such processes are easy to create by accident. To simulate $$dx = dw$$ in code, we repeat `x += sqrt(dt) * randn()`. Suppose we forget the square root, or forget `dt` altogether. With a standard Gaussian $$z$$, the wrong and the right kicks are

$$\note{gray}{\Delta u = \Delta t\,z}{variance $\Delta t^2$} \qquad \note{teal}{\Delta u = \sqrt{\Delta t}\,z}{variance $\Delta t$} \qquad \note{gray}{\Delta u = z}{variance $1$}$$

How far does each process get by time $$1$$? We take $$n$$ steps of length $$\Delta t = 1/n$$. The kicks are independent, so their variances add up, and the variance of $$u(1)$$ is

$$n\cdot\frac{1}{n^2} = \frac{1}{n} \qquad\qquad n\cdot\frac{1}{n} = 1 \qquad\qquad n\cdot 1 = n$$

Only the middle one does not depend on $$n$$. The animation shows what this does to the paths:

{% include animation.liquid path="assets/img/blog/ito_scaling.webp" still="assets/img/blog/ito_scaling-still.webp" alt="Three panels of six random paths as the number of steps grows from 4 to 256. On the left, the paths collapse onto a flat line. In the middle, they become more detailed but spread equally far. On the right, they spread further and leave the panel." caption="Six paths of each process as the steps get finer. The formula above each panel is the variance of \(u(1)\), the number of steps times the variance of one kick. The shaded band shows one standard deviation above and below zero. (a) Without the square root, the noise disappears. (b) Brownian motion spreads equally far for every step size. (c) Without \(\Delta t\), the paths spread without limit." loading="lazy" %}

All three panels use the same random numbers $$z$$. In (b), finer steps add detail to the paths, but the paths still end where they ended before. In (a), the paths end closer and closer to zero. If we added a drift, only the drift would be left in the limit, and the SDE would turn into an ODE. In (c), the paths end further and further away, so there is no limit at all. We refine the steps to make a simulation more accurate. In (a) and (c), this changes the process that we simulate.

Could another power of $$\Delta t$$ work as well? Compare one step of length $$2\,\Delta t$$ with two steps of length $$\Delta t$$. They cover the same time, so they should have the same variance. The variances of two independent kicks add up, so doubling the step has to double the variance. If the variance is $$\Delta t^\alpha$$, doubling the step multiplies it by $$2^\alpha$$, and this is $$2$$ only for $$\alpha = 1$$.

So the variance $$\Delta t$$ is not a convention. It follows from asking that the kicks are independent and that the step size does not matter. We are only free to choose a constant in front, and this is the role of $$g^2$$ in the SDE. In the variance-preserving SDE, for example, a step adds noise of variance $$\beta(t)\,\Delta t$$. If we simulate it with twice as many steps, each step has to add half as much.

### Other scalings need kicks with a memory

This argument leaves one way out, because it needs the kicks to be independent. The natural next question is whether other scalings become possible if the kicks may depend on each other. Take two neighboring kicks $$\Delta u_1$$ and $$\Delta u_2$$, and require that every kick over a step $$\Delta t$$ has mean zero and variance $$\Delta t^\alpha$$. Together, the two form one kick over $$2\,\Delta t$$, so

$$\note{gray}{(2\,\Delta t)^\alpha}{$\mathbb{E}[(\Delta u_1 + \Delta u_2)^2]$} = \note{gray}{2\,\Delta t^\alpha}{$\mathbb{E}[\Delta u_1^2] + \mathbb{E}[\Delta u_2^2]$} + 2\,\mathbb{E}[\Delta u_1\,\Delta u_2]$$

Solving for the last term gives

$$\mathbb{E}[\Delta u_1\,\Delta u_2] = \bigl(2^{\alpha-1} - 1\bigr)\,\Delta t^\alpha$$

For $$\alpha = 1$$, this is zero. For $$\alpha > 1$$, it is positive, so a kick to the right tends to be followed by another kick to the right. For $$\alpha < 1$$, it is negative, so a kick tends to be followed by one in the opposite direction. A Gaussian process with such kicks exists for every $$\alpha$$ between $$0$$ and $$2$$. It is called **fractional Brownian motion** (<span id="cite-mandelbrot1968"></span>[Mandelbrot & Van Ness, 1968](#ref-mandelbrot1968)).

The step size no longer matters for these processes, so we can ask what happens to our integral. Return to Example 2 and replace $$w$$ by $$u$$. The formulas for the start sum and the end sum hold for any path:

$$\begin{aligned} \text{start} &= \tfrac{1}{2}\,u(T)^2 - \tfrac{1}{2}\sum_k \Delta u_k^2 \\ \text{end} &= \tfrac{1}{2}\,u(T)^2 + \tfrac{1}{2}\sum_k \Delta u_k^2 \end{aligned}$$

Everything depends on the squared kicks again. There are $$T/\Delta t$$ of them, and each is $$\Delta t^\alpha$$ on average, so

$$\mathbb{E}\Bigl[\sum_k \Delta u_k^2\Bigr] = \frac{T}{\Delta t}\cdot\Delta t^\alpha = T\,\Delta t^{\alpha-1}$$

Take $$T = 1$$ and refine from 4 to 16 to 64 steps. For $$\alpha = 3/2$$, the average total falls from $$1/2$$ to $$1/4$$ to $$1/8$$. For $$\alpha = 1/2$$, it grows from $$2$$ to $$4$$ to $$8$$. For $$\alpha = 1$$, it stays at $$1$$. The figure shows this for one path of each process:

{% include figure.liquid loading="lazy" path="assets/img/blog/ito_memory.svg" alt="Three columns. Top: a smooth-looking path, a Brownian path, and a very jagged path. Bottom: stacks of squared kicks for 4, 16, and 64 steps. They shrink from 0.48 to 0.13 on the left, stay at 1.0 in the middle, and grow from 1.9 to 7.7 on the right." class="img-fluid rounded" zoomable=true caption="Top: one path \(u(t)\) for each scaling. Bottom: the squared kicks of the same path, stacked on top of each other for 4, 16, and 64 steps. The number above each stack is its height, which is the difference between the end sum and the start sum. (a) The stack shrinks to zero. (b) For Brownian motion, it keeps its height. (c) The stack grows without limit." %}

In (a), kicks tend to repeat, so the path looks smoother than a Brownian one. The stacks shrink, the start sum and the end sum meet, and the integral is $$\frac{1}{2}u(T)^2$$. This is the answer of ordinary calculus, so there would be nothing to repair. In (c), kicks tend to reverse, so the path is rougher. The stacks grow without limit, which sends the start sum to $$-\infty$$ and the end sum to $$+\infty$$. Here, taking the start of each step does not give an integral at all. Brownian motion in (b) lies exactly between the two. The squared kicks are large enough to leave a correction and small enough to keep it finite.

If ordinary calculus works in (a), why not use this process instead of Brownian motion? Because the Itô integral has mean zero, and this one does not. Its mean is $$\frac{1}{2}\mathbb{E}[u(T)^2] = \frac{1}{2}T^\alpha$$. The position before a kick now contains earlier kicks, and they tell us where the next kick will probably go. We could no longer drop the noise term when we take an expectation, as we did in both diffusion examples. We could not simulate the process by looking at the current state and drawing fresh noise either, because the next kick depends on all the earlier ones.

This is what makes the Wiener process special. The variance $$\Delta t$$ is the only scaling for which every kick is independent of the past and the step size does not matter. The extra term in Itô's lemma comes with it.

---

## References

- <span id="ref-einstein1905"></span>Einstein, A. (1905). Über die von der molekularkinetischen Theorie der Wärme geforderte Bewegung von in ruhenden Flüssigkeiten suspendierten Teilchen. [Annalen der Physik, 322(8), 549–560](https://doi.org/10.1002/andp.19053220806). <a href="#cite-einstein1905" class="reversefootnote" role="doc-backlink">↩</a>
- <span id="ref-mandelbrot1968"></span>Mandelbrot, B. B. & Van Ness, J. W. (1968). Fractional Brownian Motions, Fractional Noises and Applications. [SIAM Review, 10(4), 422–437](https://doi.org/10.1137/1010093). <a href="#cite-mandelbrot1968" class="reversefootnote" role="doc-backlink">↩</a>
- <span id="ref-oksendal2003"></span>Øksendal, B. (2003). Stochastic Differential Equations: An Introduction with Applications (6th ed.). [Springer](https://doi.org/10.1007/978-3-642-14394-6). <a href="#cite-oksendal2003" class="reversefootnote" role="doc-backlink">↩</a>
- <span id="ref-song2021"></span>Song, Y., Sohl-Dickstein, J., Kingma, D. P., Kumar, A., Ermon, S. & Poole, B. (2021). Score-Based Generative Modeling through Stochastic Differential Equations. [ICLR 2021](https://openreview.net/forum?id=PxTIG12RRHS). <a href="#cite-song2021" class="reversefootnote" role="doc-backlink">↩</a>
