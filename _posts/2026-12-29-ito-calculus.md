---
layout: post
title: "Itô Calculus: The Chain Rule for Noisy Paths"
date: 2026-12-29
last_updated: 2026-12-31
description: "Why a stochastic differential equation needs its own integral, and why the chain rule gains an extra term. Derived step by step from small random kicks."
post_type: tutorial
authors: ["Sungsoo Ahn"]
categories: [generative-modeling]
tags: [ito-calculus, stochastic-differential-equations, diffusion-models]
toc:
  sidebar: left
related_posts: false
---

<p style="color: #666; font-size: 0.9em; margin-bottom: 1.5em;">
<em>Note: This post is a companion to my post on <a href="/blog/2026/fokker-planck-equation/">the Fokker-Planck equation</a>, whose appendix uses Itô's lemma. It assumes calculus and basic probability, and no prior contact with stochastic calculus.</em>
</p>

## Introduction

Diffusion models turn data into noise with a **stochastic differential equation**, or SDE. The name suggests an ordinary differential equation (ODE) with some randomness added. The randomness, however, breaks the integral that gives a differential equation its meaning. Itô calculus was built to repair it.

### An ODE is an integral

We write an ODE as

$$dx = f(x, t)\,dt$$

In a short time $$dt$$, the point $$x$$ moves by its velocity $$f(x, t)$$ times $$dt$$. To find where $$x$$ ends up, we add up all these small moves:

$$x(T) = x(0) + \int_0^T f(x(t), t)\,dt$$

The integral is a limit of sums: cut the time into small steps, multiply the length of each step by the velocity during that step, and add up the results.

### An SDE is an integral too

An SDE adds a second term:

$$dx = \underbrace{f(x, t)\,dt}_{\text{drift}} + \underbrace{g(x, t)\,dw}_{\text{noise}}$$

The drift $$f$$ is the velocity from before. The noise comes from **Brownian motion** $$w(t)$$, the path of a point that is pushed at random all the time. It starts at zero. Over a step $$\Delta t$$ it moves by a Gaussian random amount, independent of everything that happened earlier:

$$\Delta w \sim \mathcal{N}(0, \Delta t)$$

The kicks have mean zero, so they prefer no direction, and the coefficient $$g$$ sets their strength.

{% include figure.liquid loading="eager" path="assets/img/blog/ito_sde.svg" alt="Three panels of paths that start at the same point. With drift only, one smooth curve decays to zero. With noise only, several jagged paths spread out around the starting point. With both, jagged paths move toward zero and keep fluctuating around it." class="img-fluid rounded" zoomable=true caption="The two parts of an SDE, for \(f = -2x\) and \(g = 1\), starting from \(x = 2\). (a) Drift alone is an ODE and gives one smooth path. (b) Noise alone gives Brownian motion, shifted to the starting point. Six random paths are shown. (c) With both, the paths fluctuate around the drift curve from (a), which is their average." %}

We could divide the ODE by $$dt$$ and write it with a derivative, $$dx/dt = f(x, t)$$. For the SDE this fails, because a Brownian path is too rough to have a velocity. A kick over a step $$\Delta t$$ has variance $$\Delta t$$, so its typical size is $$\sqrt{\Delta t}$$. The velocity $$\Delta w/\Delta t$$ then has typical size $$1/\sqrt{\Delta t}$$, which grows without limit as the step shrinks. Hence, $$dw/dt$$ does not exist. An SDE can therefore only mean an integral equation:

$$x(T) = x(0) + \int_0^T f(x, t)\,dt + \int_0^T g(x, t)\,dw$$

The first integral is an ordinary one. The second is new. Instead of small amounts of time $$dt$$, it adds up small kicks $$dw$$, each multiplied by $$g$$.

It is tempting to define it in the same way as before, as a limit of sums. This does not work. The value of an ordinary integral does not depend on where in each step we read off the integrand. The value of the noise integral does, and the difference does not go away as the steps shrink. The integral has to be defined anew, and the familiar rules of calculus have to be checked again. The result is called **Itô calculus**.

This post first recalls what an ordinary integral is, and shows how it fails for the simplest SDE. It then defines the integral that replaces the ordinary one, and derives the new chain rule step by step. At the end, we use this rule to answer two questions about diffusion models.

## Why We Need a New Calculus

### What an ordinary integral is

To see exactly what goes wrong with the noise integral, we need the precise definition of an ordinary one:

> **Riemann integral.** Cut $$[0, T]$$ into steps $$0 = t_0 < t_1 < \dots < t_n = T$$, and pick any point $$s_k$$ in each step, so that $$t_k \le s_k \le t_{k+1}$$. Then
>
> $$\int_0^T h(t)\,dt = \lim\,\sum_{k=0}^{n-1} h(s_k)\,(t_{k+1} - t_k)$$
>
> where the longest step shrinks to zero. The integral exists only if every choice of the points $$s_k$$ leads to the same limit.
{: .block-definition }

The last sentence is the important one. The definition does not tell us which point to pick. It requires that the choice does not matter. For a continuous function, this is always true:

{% include figure.liquid loading="eager" path="assets/img/blog/ito_riemann.svg" alt="Two panels of rectangles under the same smooth purple curve. With six wide steps, thick teal slabs separate the rectangles with start and end heights. With 32 narrow steps, the slabs are thin slivers." class="img-fluid rounded" zoomable=true caption="The Riemann integral of a velocity \(f\) as a sum of rectangles. Each rectangle can take its height from the start or the end of its step. The teal slabs show where the two heights differ. (a) With wide steps, the choice matters. (b) With narrow steps, the slabs almost disappear, and both choices give the area under the curve." %}

The noise integral adds up kicks instead of time. The natural idea is to keep this definition and replace only the length of each step, $$t_{k+1} - t_k$$, by the kick during that step:

$$\int_0^T h(t)\,dw \;\overset{?}{=}\; \lim\,\sum_{k=0}^{n-1} h(s_k)\,\bigl[w(t_{k+1}) - w(t_k)\bigr]$$

We may again pick any point $$s_k$$ in each step, and we again need every choice to lead to the same limit. Let us test this on two examples. In the first, every kick is multiplied by one. In the second, every kick is multiplied by the current position of the path.

### Example 1: $$dx = dw$$ {#example-1}

Remove the drift and set $$g = 1$$. What remains is the simplest SDE of all, which we start at $$x(0) = 0$$:

$$dx = dw$$

Every kick is multiplied by one, so there is no value to choose, and the kicks simply add up:

$$x(T) = \int_0^T dw = w(T)$$

The solution is Brownian motion itself. In this example, nothing goes wrong.

### Example 2: $$dy = x\,dw$$ {#example-2}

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

$$\underbrace{\sum_k w_k\,\Delta w_k}_{\text{start: before the kick}} \qquad \underbrace{\sum_k w_{k+1}\,\Delta w_k}_{\text{end: after the kick}}$$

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

for every $$n$$. In both cases there is one term per step, so twice as many steps give twice as many terms. What differs is how fast each term shrinks. The figure stacks the terms on top of each other:

{% include figure.liquid loading="eager" path="assets/img/blog/ito_survive.svg" alt="Two panels of stacked blocks for 4, 8, 16, and 32 steps. For the smooth path, the stacks have heights 1/4, 1/8, 1/16, and 1/32. For coin flips, every stack has height 1, made of more and thinner blocks." class="img-fluid rounded" zoomable=true caption="The sum \(\sum_k\Delta w_k^2\), which is the difference between the end sum and the start sum. Each stack has \(n\) blocks, one per step, and the height of a block is the value of its term \(\Delta w_k^2\). (a) For the smooth path \(w(t) = t\), the stack shrinks to zero. (b) For coin flips, the stack always has height one." %}

Each block stands for one teal square from the previous figure. Its height shows the area of that square. Compare 4 steps with 8 steps:

- For the **smooth path**, a term shrinks from $$1/16$$ to $$1/64$$, which is four times smaller. Twice as many terms cannot make up for this, and the stack is halved.
- For the **coin flips**, a term shrinks from $$1/4$$ to $$1/8$$, which is only two times smaller. Twice as many terms make up for it exactly, and the stack keeps its height.

A Brownian path behaves like the coin flips. Its kicks are Gaussian, so the terms have different sizes, but each is $$\Delta t$$ on average. There are $$T/\Delta t$$ of them, so they add up to $$T$$ on average, however fine the steps are. The next animation shows what this means for the start and end sums themselves:

{% include animation.liquid path="assets/img/blog/ito_two_sums.webp" still="assets/img/blog/ito_two_sums-still.webp" alt="Running totals of the two sums as the number of steps grows from 4 to 4096. For a smooth path, the shaded gap between them closes. For a Brownian path, the gap stays open and widens steadily with time." caption="Running totals of the two sums up to time \(t\), as the steps get finer. (a) If we replace \(w\) by a smooth path, the gap closes and both sums agree. (b) For a Brownian path, the gap never closes. Ordinary calculus would give \(\frac{1}{2}w(t)^2\), which lies halfway between the two curves. Neither sum gives it." %}

For a Brownian path, the start sum and the end sum never meet. On average, they stay a distance $$T$$ apart, and we will see below that this distance becomes exactly $$T$$ along each path. The ordinary definition asks for one limit and finds two, so the symbol $$\int w\,dw$$ has no meaning until we say which point of the step we use.

## The Itô Integral {#ito-integral}

The Riemann integral lets us pick any point $$s_k$$ in each step. Itô's solution is to give up this freedom and always take the start of the step, $$s_k = t_k$$:

> **Itô integral.** Let $$h(t)$$ be continuous and depend only on information available up to time $$t$$. Then
>
> $$\int_0^T h(t)\,dw = \lim_{n\to\infty}\sum_{k=0}^{n-1}h(t_k)\,\bigl[w(t_{k+1}) - w(t_k)\bigr]$$
>
> where the limit is in probability as the partition $$0 = t_0 < \dots < t_n = T$$ is refined.
{: .block-definition }

Why the start of the step? At that moment, the next kick has not happened yet. This matches how we simulate an SDE: look at the current state, compute $$g$$, and only then draw the noise. It also has a very useful consequence.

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

$$\int_0^T w\,dw = \tfrac{1}{2}\,w(T)^2 - \tfrac{1}{2}\,T$$

It differs from the ordinary answer by $$\frac{1}{2}T$$. This is not a flaw of the definition. It tells us that the ordinary chain rule, which gave the ordinary answer, needs a correction.

### Two other integrals

Itô's choice is not the only one. Papers that run a process backward in time, and many papers in physics, use two other integrals. They differ only in which value of $$h$$ they use in each step:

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

### First, the square

Return to $$dx = dw$$ with $$x(0) = 0$$, and take $$\varphi = x^2 = w^2$$.

**The total change is a sum.** The square starts at zero and ends at $$w(T)^2$$. We can write this as the sum of its changes over all steps, because the values in between cancel:

$$w(T)^2 = \sum_k \bigl(w_{k+1}^2 - w_k^2\bigr)$$

**One step.** The step ends at $$w_{k+1} = w_k + \Delta w_k$$. Multiply out its square:

$$w_{k+1}^2 - w_k^2 = (w_k + \Delta w_k)^2 - w_k^2 = 2w_k\,\Delta w_k + \Delta w_k^2$$

**Add up all steps.** The total change splits into two sums:

$$w(T)^2 = 2\sum_k w_k\,\Delta w_k + \sum_k \Delta w_k^2$$

We can draw this equation. Take a square with side $$w(T)$$, and mark the positions $$w_1, w_2, \dots$$ along its sides:

{% include figure.liquid loading="eager" path="assets/img/blog/ito_tiling.svg" alt="Three squares. First, a square of side w k grows by two amber strips and one teal corner square. Second, a large square is filled with amber rectangles on both sides of the diagonal and five teal squares along the diagonal. Third, with forty steps, the teal squares are tiny and the amber regions are nearly two triangles." class="img-fluid rounded" zoomable=true caption="The square \(w(T)^2\), cut at the positions of the path. For simplicity, all kicks go up here. (a) One kick makes the square larger by two strips of area \(w_k\,\Delta w_k\) and one small square \(\Delta w_k^2\). (b) After all kicks, the strips (amber) fill the two sides of the diagonal, and the small squares (teal) lie along it. (c) For a smooth path, finer steps make the small squares disappear. Each side becomes a triangle of area \(\int w\,dw\)." %}

Look at the strips below the diagonal in (b). Each has width $$\Delta w_k$$ and height $$w_k$$, the position before the kick. They are the rectangles of the integral $$\int w\,dw$$, with the height taken at the start of each step. The strips above the diagonal are a second copy. So the large square consists of two copies of the integral, and the small squares that are left over.

For a smooth path, nothing is left over in the end. The square is two copies of the integral, $$w(T)^2 = 2\int w\,dw$$, and this is the ordinary chain rule. A Brownian path is different because it does not simply climb to $$w(T)$$. It goes back and forth all the time.

What happens to the area when the path goes up and comes back? Suppose it moves from 3 to 4 and back to 3. The kick up adds two strips of length 3 and one small square, $$6 + 1 = 7$$. The kick down starts from 4, so it removes two strips of length 4 and still adds a small square, $$-8 + 1 = -7$$. The large square is back to $$9$$, as it should be. The strips contributed $$6 - 8 = -2$$ and the small squares $$1 + 1 = 2$$. So the small squares pile up in every step, whichever way the path moves. The strips have no preferred sign, and their sum averages to zero over many paths.

Now take the limit of both sums. The first sum multiplies each kick by the position before it, so it becomes the Itô integral, $$2\int_0^T w\,dw$$. The second is the sum of the squared kicks. In the previous section, we saw that it becomes the elapsed time $$T$$. Together,

$$w(T)^2 = 2\int_0^T w\,dw + T$$

{% include figure.liquid loading="eager" path="assets/img/blog/ito_split.svg" alt="Three plots joined by an equals sign and a plus sign. Left: the jagged curve of w squared, always above zero. Middle: a jagged curve with the same jumps that goes below zero. Right: a nearly straight line rising from zero to one." class="img-fluid rounded" zoomable=true caption="The same equation along one Brownian path, with 4,000 steps. The square \(w(t)^2\) (left) is the sum of two running totals. The first (middle) becomes the Itô integral \(2\int w\,dw\). It has all the randomness, and it can go below zero. The second (right) is the sum of the squared kicks, which grows like time." %}

The ordinary chain rule keeps only the first sum. The second one, $$T$$, is the term that was missing at the beginning. The Itô integral has mean zero, so the average is now $$\mathbb{E}[w(T)^2] = T$$, as it should be.

Written for a short time $$dt$$, the corrected rule is

$$d(x^2) = 2x\,dx + dt$$

### Any smooth function

The same three moves work for any smooth function $$\varphi$$. We stay with $$dx = dw$$ for now.

**The total change is a sum.** As before, the values in between cancel:

$$\varphi(x(T)) - \varphi(x(0)) = \sum_k \bigl[\varphi(x_{k+1}) - \varphi(x_k)\bigr]$$

**One step.** We cannot multiply out a general function, but we can use its Taylor expansion around the start of the step:

$$\varphi(x_{k+1}) - \varphi(x_k) \approx \underbrace{\varphi'(x_k)\,\Delta x_k}_{\text{first order}} + \underbrace{\tfrac{1}{2}\,\varphi''(x_k)\,\Delta x_k^2}_{\text{second order}}$$

The first-order part is the change along the tangent line. The second-order part is there because the curve bends away from its tangent. For $$\varphi = x^2$$, we have $$\varphi' = 2x$$ and $$\varphi'' = 2$$, and these are the two terms from above.

**What cancels.** A kick to the right and a kick to the left are equally likely, so we compare the two. Take $$\varphi = x^2$$ again, and let the position start at $$x_k = 1$$. A point on the graph shows the position $$x$$ on the horizontal axis and its square $$\varphi(x)$$ as the height. There are three points to look at:

- **Start:** the position is 1, and the height is $$\varphi(1) = 1^2 = 1$$.
- **After a right kick,** $$\Delta x_k = +1$$: the position is 2, and the height is $$\varphi(2) = 2^2 = 4$$.
- **After a left kick,** $$\Delta x_k = -1$$: the position is 0, and the height is $$\varphi(0) = 0^2 = 0$$.

So the right kick changes the height by $$4 - 1 = 3$$, and the left kick by $$0 - 1 = -1$$. Now split each change into its two parts. At the start, the slope is $$\varphi'(1) = 2$$, so the first-order part is $$2\,\Delta x_k$$. With $$\varphi'' = 2$$, the second-order part is $$\tfrac{1}{2}\cdot 2\,\Delta x_k^2 = \Delta x_k^2$$:

$$\begin{aligned}
\text{right:}\quad \varphi(2) - \varphi(1) &= \phantom{-}3 = \underbrace{2\cdot(+1)}_{\text{first order: } +2} + \underbrace{(+1)^2}_{\text{second order: } +1} \\
\text{left:}\quad \varphi(0) - \varphi(1) &= -1 = \underbrace{2\cdot(-1)}_{\text{first order: } -2} + \underbrace{(-1)^2}_{\text{second order: } +1}
\end{aligned}$$

{% include figure.liquid loading="eager" path="assets/img/blog/ito_step.svg" alt="Left: the curve x squared, with position on the horizontal axis and height on the vertical axis, and its tangent at position one. A right kick raises the height by two along the tangent and one more to the curve, from one to four. A left kick lowers it by two along the tangent and raises it by one to the curve, from one to zero. Right: the two first-order arrows point in opposite directions and sum to zero. The two second-order arrows both point up and sum to two." class="img-fluid rounded" zoomable=true caption="(a) The dark dot is the start, at position 1 and height 1. The open dots are the two possible results of the kick. Each arrow is a change in height: amber along the tangent line (first order), teal from the tangent to the curve (second order). (b) The same four arrows, sorted by order. The first-order arrows are equally long and point in opposite directions, so they cancel. The second-order arrows both point up, so they add." %}

Add the two kicks. The first-order parts cancel, $$2 - 2 = 0$$. The second-order parts do not, $$1 + 1 = 2$$. The reason is visible in the formula: $$\Delta x_k$$ changes sign with the direction of the kick, and $$\Delta x_k^2$$ does not.

**What is left on average.** We wanted to know why $$x^2$$ grows on average, so we ask for the average height after the kick. Draw a line from the left result to the right result. The two are equally likely, so the average height is the height at the middle of this line, right above the start:

{% include figure.liquid loading="eager" path="assets/img/blog/ito_midpoint.svg" alt="Two plots of height against position. Left: a line connects height minus one at position zero with height three at position two, and its midpoint is the starting point at height one. Right: arrows lift both ends by one onto the curve, to heights zero and four. The midpoint of the new line is at height two, one above the starting point." class="img-fluid rounded" zoomable=true caption="Open dots: the heights after a left and a right kick. Diamond: the middle of the line that connects them, which is their average height. (a) If we count only the first-order part, the kicks end on the tangent, at heights \(1 - 2 = -1\) and \(1 + 2 = 3\). The average is 1, the same as the start. (b) The second-order part adds 1 to both heights, which puts them on the curve, at 0 and 4. The average also rises by 1, to 2." %}

In (a), we count only the first-order part. From height 1, the right kick leads to $$1 + 2 = 3$$ and the left kick to $$1 - 2 = -1$$. Their average is $$\frac{-1+3}{2} = 1$$, which is the height we started from. This is the cancellation again.

In (b), we also count the second-order part, which adds 1 to each height. The kicks now end at their true heights, $$3 + 1 = 4 = \varphi(2)$$ and $$-1 + 1 = 0 = \varphi(0)$$. Their average is $$\frac{0+4}{2} = 2$$. So a kick raises the height by $$2 - 1 = 1$$ on average, and this is exactly the second-order part $$\tfrac{1}{2}\varphi''\,\Delta x_k^2$$.

Along a path, only one of the two kicks happens in each step, so the first-order parts do not cancel exactly. They cancel on average. Their sum goes up and down at random, while the second-order parts of a curve that bends upward add up steadily.

**Add up all steps.** With $$\Delta x_k = \Delta w_k$$, the two parts give two sums again:

$$\underbrace{\sum_k \varphi'(x_k)\,\Delta w_k}_{\to\;\int_0^T \varphi'(x)\,dw} \;+\; \underbrace{\frac{1}{2}\sum_k \varphi''(x_k)\,\Delta w_k^2}_{\to\;\frac{1}{2}\int_0^T \varphi''(x)\,dt}$$

The first sum evaluates $$\varphi'$$ at the start of each step, so it becomes an Itô integral. The second sum is a sum of squared kicks, each multiplied by $$\varphi''$$. During a short stretch of time, $$\varphi''$$ hardly changes, and the squared kicks add up to the length of that stretch. So $$\Delta w_k^2$$ can be replaced by $$\Delta t$$, and the sum becomes an ordinary integral over time. In the limit,

$$\varphi(x(T)) - \varphi(x(0)) = \int_0^T \varphi'(x)\,dw + \frac{1}{2}\int_0^T \varphi''(x)\,dt$$

Why can we stop at the second term? The next Taylor term contains $$\Delta w_k^3$$, which has size $$\Delta t^{3/2}$$. There are $$T/\Delta t$$ steps, so all of these terms together are at most of order $$\sqrt{\Delta t}$$, and they vanish. For a smooth path, $$\Delta x_k$$ itself has size $$\Delta t$$, so already the second term vanishes. This is why ordinary calculus never sees it.

### Adding the drift

Now let $$x$$ follow the full SDE, $$dx = f\,dt + g\,dw$$. Only the size of one step changes:

$$\Delta x_k \approx f\,\Delta t + g\,\Delta w_k$$

In the first-order part, we simply insert this. In the second-order part, we need its square:

$$\Delta x_k^2 \approx \underbrace{g^2\,\Delta w_k^2}_{\text{size } \Delta t} + \underbrace{2fg\,\Delta t\,\Delta w_k}_{\text{size } \Delta t^{3/2}} + \underbrace{f^2\,\Delta t^2}_{\text{size } \Delta t^2}$$

Anything smaller than $$\Delta t$$ vanishes when we add up the steps, so only the first term survives. One step then changes $$\varphi$$ by

$$\varphi(x_{k+1}) - \varphi(x_k) \approx \underbrace{\varphi' f\,\Delta t + \varphi' g\,\Delta w_k}_{\text{first order}} + \underbrace{\tfrac{1}{2}\,\varphi''\,g^2\,\Delta w_k^2}_{\text{second order}}$$

A single squared kick is still random. Only when we add up all steps do the squared kicks turn into elapsed time, exactly as before, and the second-order part becomes $$\frac{1}{2}\int\varphi''\,g^2\,dt$$. If $$\varphi$$ also depends directly on time, it gains the ordinary term $$\frac{\partial\varphi}{\partial t}\,\Delta t$$ in each step. We write the result for a short time $$dt$$:

> **Itô's lemma in one dimension.** For $$dx = f\,dt + g\,dw$$ and a smooth function $$\varphi(x, t)$$,
>
> $$d\varphi = \Bigl(\frac{\partial\varphi}{\partial t} + f\,\varphi' + \underbrace{\frac{g^2}{2}\,\varphi''}_{\text{new}}\Bigr)dt + g\,\varphi'\,dw$$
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

{% include figure.liquid loading="eager" path="assets/img/blog/ito_surfaces.webp" alt="Three translucent surfaces, each with a dark center point and eight points around it. On the bowl all eight are higher and an arrow points up. On the saddle two are higher, two are lower, and four are level. On the hill all eight are lower and an arrow points down." class="img-fluid rounded" zoomable=true caption="Eight equally likely kicks of the same length from the dark center point. Teal points are higher than the center, red points are lower, and purple points are level with it. The arrow goes from the center to the average height of the eight points. (a) A bowl curves up in both directions. (b) On this saddle, \(x^2 - y^2\), the two curvatures cancel. (c) A hill curves down in both directions." %}

The Laplacian answers a simple question: is the average over nearby points higher or lower than the value here? On the saddle in the figure, one direction curves up and the other curves down by the same amount. A single kick can still change the height, but the average change is zero. If one of the two curvatures were stronger, it would decide the sign of the average.

> **Itô's lemma.** For $$d\mathbf{x} = \mathbf{f}(\mathbf{x},t)\,dt + g(t)\,d\mathbf{w}$$ in $$\mathbb{R}^D$$ and a smooth function $$\varphi(\mathbf{x}, t)$$,
>
> $$d\varphi = \Bigl(\frac{\partial\varphi}{\partial t} + \mathbf{f}\cdot\nabla\varphi + \frac{g^2}{2}\,\nabla^2\varphi\Bigr)dt + g\,\nabla\varphi\cdot d\mathbf{w}$$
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

$$d\,\lVert\mathbf{x}\rVert^2 = \beta\,\bigl(\underbrace{-\lVert\mathbf{x}\rVert^2}_{\text{drift shrinks}} + \underbrace{D}_{\text{noise grows}}\bigr)\,dt + 2\sqrt{\beta}\;\mathbf{x}\cdot d\mathbf{w}$$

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

### From one function to the whole density

In both examples, we chose one function and learned one number about the distribution. If we keep $$\varphi$$ arbitrary instead, we learn about every average at once, and that determines the density itself. Moving the derivatives from $$\varphi$$ onto the density turns Itô's lemma into the Fokker-Planck equation. The appendix of the [Fokker-Planck post](/blog/2026/fokker-planck-equation/#ito-calculus) carries out this derivation in a few lines, and the post then uses the equation to obtain the probability-flow ODE and the reverse-time SDE.

---

## References

- <span id="ref-oksendal2003"></span>Øksendal, B. (2003). Stochastic Differential Equations: An Introduction with Applications (6th ed.). [Springer](https://doi.org/10.1007/978-3-642-14394-6). <a href="#cite-oksendal2003" class="reversefootnote" role="doc-backlink">↩</a>
- <span id="ref-song2021"></span>Song, Y., Sohl-Dickstein, J., Kingma, D. P., Kumar, A., Ermon, S. & Poole, B. (2021). Score-Based Generative Modeling through Stochastic Differential Equations. [ICLR 2021](https://openreview.net/forum?id=PxTIG12RRHS). <a href="#cite-song2021" class="reversefootnote" role="doc-backlink">↩</a>
