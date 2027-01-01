---
layout: post
title: "From Jarzynski's Equality to Diffusion Models"
date: 2026-03-14
last_updated: 2027-01-01
description: "How the work on a bead in a moving bowl becomes the weight of annealed importance sampling, and how the same path ratio trains diffusion models and GFlowNets."
post_type: technical-note
selected: true
authors: ["Sungsoo Ahn"]
order: 1
series: stochastic-generative-models
series_title: "Stochastic Processes and Generative Models"
series_description: "How the work on a bead in a moving bowl becomes the weight of annealed importance sampling, and how the same path ratio trains diffusion models and GFlowNets."
series_order: 3
categories: [generative-modeling]
tags: [non-equilibrium-statistical-mechanics, path-measures, free-energy, generative-models]
toc:
  sidebar: left
related_posts: false
---

<p style="color: #666; font-size: 0.9em; margin-bottom: 1.5em;">
<em>Note: This post connects non-equilibrium statistical mechanics and generative modeling: AIS, diffusion models, and GFlowNet trajectory balance can all be read through the same forward/reverse path-measure ratio. The continuous-time view follows <a href="https://openreview.net/forum?id=PP1rudnxiW">Controlled Monte Carlo Diffusions</a> (CMCD, Vargas et al., 2024), and the connection became concrete for me through work from our group on <a href="https://openreview.net/forum?id=WQV9kB1qSU">transition path sampling with diffusion models</a>.</em>
</p>

## Introduction

Consider a small bead in a bowl. The bead is pulled toward the bottom of the bowl and jitters at random because of its surroundings. If the bowl stands still, the bead settles into an equilibrium distribution, which is large where its potential energy $$U$$ is small. This is the Boltzmann distribution $$p \propto e^{-\beta U}$$, where $$\beta$$ is the inverse temperature.

Now we move the bowl through the positions $$k = 0, 1, \ldots, K$$. At each position, the bead has a different potential energy $$U_k$$, and hence a different equilibrium distribution $$p_k \propto e^{-\beta U_k}$$. Moving the bowl therefore traces out a path of probability distributions, $$p_0, p_1, \ldots, p_K$$. The bead follows this path, but it needs time to catch up:

{% include animation.liquid path="assets/img/blog/pm_intro_bead.webp" still="assets/img/blog/pm_intro_bead-still.webp" alt="Left: a teal bead jitters near the bottom of a translucent bowl, then the bowl slides to the right and the bead trails behind on its left wall. Right: bell curves appear one above the other, each further to the right, from p_0 at the bottom to p_K at the top. A jagged teal line, the path of the bead, climbs through the curves and ends on the left edge of the last one." caption="Left: a bead in a bowl that first stands still and then moves to the right in 30 steps. Right: the equilibrium distribution at each position of the bowl, from \(p_0\) at the bottom to \(p_K\) at the top. The dark curve belongs to the current position, and we keep every fifth curve. The teal line is the position of the bead." %}

While the bowl stands still, the bead jitters around the peak of $$p_0$$. Once the bowl moves, each step adds a new distribution a little further to the right. The teal line shows where the bead was at each step. It moves to the right as well, but more slowly than the curves, and it ends at the left edge of $$p_K$$. Another bead would take a different path, but most of them fall behind in the same way. When the bowl arrives at its last position, the beads are therefore not distributed according to $$p_K$$ yet.

Machine learning follows such paths on purpose. Suppose that we would like to draw samples from a distribution $$p_K = \hat{p}_K/Z_K$$, where we can only evaluate the unnormalized density $$\hat{p}_K$$, such as a Bayesian posterior. Or we would like to know the normalizer $$Z_K = \int \hat{p}_K(\mathbf{x})\,d\mathbf{x}$$. This includes the probability of a rare event, e.g., how often a generative model produces a harmful output: we take $$\hat{p}_K$$ to be the original distribution where the event happens and zero elsewhere, and $$Z_K$$ is the probability of the event. In both cases, we can start from an easy distribution $$p_0$$ and choose a path of distributions that leads to $$p_K$$.

**Annealed importance sampling** (AIS, <span id="cite-neal2001"></span>[Neal, 2001](#ref-neal2001)) moves samples along this path, using one random step $$T_k$$ for each distribution. The samples lag behind just like the bead, so they do not end up exactly at $$p_K$$. AIS corrects for this by giving each run $$\mathbf{x}_0, \ldots, \mathbf{x}_K$$ an importance weight:

$$w = \note{gray}{\frac{\hat{p}_K(\mathbf{x}_K)}{\hat{p}_0(\mathbf{x}_0)}}{end over start}\;\times\;\note{gray}{\prod_{k=0}^{K-1}\frac{\tilde{T}_{k+1}(\mathbf{x}_k\mid\mathbf{x}_{k+1})}{T_{k+1}(\mathbf{x}_{k+1}\mid\mathbf{x}_k)}}{steps back over steps forward}$$

Here, $$\tilde{T}_k$$ is the step $$T_k$$ run in reverse. The average weight is exactly $$Z_K/Z_0$$, no matter how far the samples lag behind.

What is this weight for the bead? Inserting $$\hat{p}_k = e^{-\beta U_k}$$, the first factor tells us how much the energy of the bead changed from start to end. The second factor tells us how much energy it received from its surroundings on the way, i.e., the heat. Whatever part of the energy change is not heat must have come from us moving the bowl. This is the work $$W$$, and the weight is simply $$w = e^{-\beta W}$$. Averaging over many runs gives

$$\langle e^{-\beta W}\rangle = e^{-\beta\Delta F}$$

where $$\Delta F$$ is the *free energy difference* between the two states, which is $$-\frac{1}{\beta}\ln\frac{Z_K}{Z_0}$$. This is **Jarzynski's equality** (<span id="cite-jarzynski1997"></span>[Jarzynski, 1997](#ref-jarzynski1997)). It says that we can learn a property of two equilibrium states from the work we spend while moving between them, even if we move so fast that the bead is never in equilibrium on the way. It is usually stated in continuous time, where the potential changes smoothly instead of in steps.

Note that the equality averages the exponential of the work. The average of the work itself is never smaller than $$\Delta F$$, and it is usually larger. As we will see, the excess measures how easily we can tell a process from its reverse. The same measure is what we minimize when we train a diffusion model.

In this post, we will first follow the bead. We will move the bowl in small steps, compare the process with its reverse, and find that the ratio of the two path measures is given by the work. We will then replace the bowl by any path of distributions, which gives AIS. From the same ratio, we obtain Jarzynski's equality, the second law of thermodynamics, and Crooks' theorem, each together with its counterpart in AIS. Only then do we move to continuous time, where the ratio depends on the drifts of two stochastic processes. This is the form that applies to diffusion models. Finally, I will discuss how it is used to train diffusion models, learned samplers, and GFlowNets.

## A Bead in a Moving Bowl

The weight has to make up for the delay of the bead. Before we derive it, let us look at this delay and at what it reveals about a process.

### Which way is the film playing?

Consider the following two simulations. In the first simulation, we move the bowl to the right. In the second simulation, we move the bowl to the left and play the resulting trajectory backward. Hence, in both animations below, the bowl moves to the right. Can you tell which one corresponds to the first simulation?

{% include animation.liquid path="assets/img/blog/pm_which_way.webp" still="assets/img/blog/pm_which_way-still.webp" alt="Two looping films side by side. In both, a translucent bowl holding small beads slides to the right. In film A the beads trail behind on the left wall. In film B they sit ahead on the right wall." caption="Film A and film B. Each bead moves randomly and independently of the others. One of the films is played backward." %}

Film B corresponds to the second simulation. Notice that in film A, the beads tend to be on the left of the center of the bowl. This is quite natural since it takes some time for the beads to follow the movement of the bowl. For the same reason, when we move the bowl to the left, the beads tend to be on the right. Reversing the order of the frames preserves this spatial relationship.

We recognized the films by where the beads sit in a frame. Let us describe this with the path of distributions $$p_0, \ldots, p_K$$ that the bowl traces out from left to right. In every frame, there are two distributions over the position of a bead.

The first is the point $$p_k \propto e^{-\beta U_k}$$ on this path. It is the target set by the bowl: if the bowl stopped at its $$k$$-th position and we waited, the beads would settle into $$p_k$$. The second is the distribution of the beads themselves. If we freeze the film at this frame, the many beads in the picture show a density $$\rho_k$$. It chases the target but does not have to match it.

{% include animation.liquid path="assets/img/blog/pm_film_distributions.webp" still="assets/img/blog/pm_film_distributions-still.webp" alt="Films A and B with density curves below each. In film A the filled bead density starts on top of the dashed bowl density and falls behind it. In film B it starts ahead of the dashed curve and meets it at the end." caption="Each frame of a film is a distribution. The dashed curve \(p_k\) is where the beads would settle in the current bowl. The filled curve \(\rho_k\) is the exact density of the beads, and the dots are the beads in the picture. Film A starts at equilibrium and falls behind. Film B starts ahead and ends at equilibrium." %}

The two films have the same target in each frame when viewed in the order shown above. However, we start each simulation in equilibrium. Hence, the initial frame of film A and the *final* frame of film B correspond to equilibrium samples. In particular, the last frame of film A does not show the target $$p_K$$, but the last frame of film B does.

A single frame does not tell us how the beads moved. If we follow one bead through all frames, we see a path $$\mathbf{x}_0, \ldots, \mathbf{x}_K$$. If we look at all beads in one frame, we see the density $$\rho_k$$. Only all beads in all frames together show the distribution over whole paths, which is called a **path measure**. Note the difference to the path of distributions, which only describes the bowl. We write $$\mathcal{P}_F$$ for the path measure of the forward process in film A, and $$\mathcal{P}_R$$ for the path measure of the reverse process in film B. The path measure determines the density of every frame. The converse does not hold in general, since the densities do not specify the dependence between consecutive frames.

Suppose now that we only see the path of a single bead. To decide which film it came from, we should compare how likely the path is under $$\mathcal{P}_F$$ and under $$\mathcal{P}_R$$. For this, we need to describe how a bead moves from one frame to the next.

### Work and heat

Let us move the bowl in small steps, where each step has two parts. A **shift** moves the bowl a little while the bead stays in place. A **relaxation** lets the bead move for a short time while the bowl stays in place.

> **Bead in a moving bowl.** The center of the bowl moves from $$0$$ to $$L$$ along the first axis in $$K$$ steps of size $$\delta = L/K$$. With the center at $$\mathbf{c}_k$$, the potential energy is $$U_k(\mathbf{x}) = \frac{1}{2}\lVert\mathbf{x}-\mathbf{c}_k\rVert^2$$. The bead starts in equilibrium, $$\mathbf{x}_0\sim p_0$$. After the shift from $$U_k$$ to $$U_{k+1}$$, it relaxes for a time $$\tau$$:
>
> $$\begin{aligned}
> \mathbf{x}_{k+1} ={}& \mathbf{c}_{k+1} + e^{-\tau}(\mathbf{x}_k - \mathbf{c}_{k+1})\\
> &+ \sqrt{(1-e^{-2\tau})/\beta}\;\mathbf{z},\quad \mathbf{z}\sim\mathcal{N}(\mathbf{0},I)
> \end{aligned}$$
>
> The figures use $$\beta = 1$$, $$L = 3$$, and $$\tau = 1/30$$.
{: .block-example }

The relaxation brings the bead closer to the center by a factor of $$e^{-\tau}$$ and adds noise. The amount of noise is chosen such that a bead in equilibrium stays in equilibrium: the variance $$1/\beta$$ shrinks to $$e^{-2\tau}/\beta$$, and the noise adds the rest.

What happens to the energy of the bead in these two moves? The shift changes it because we moved the bowl under the bead. This energy comes from us, and we call it the **work**. The relaxation changes it because the bead moved in a bowl that stands still. This energy is exchanged with the surroundings that make the bead jitter, and we call it the **heat**.

{% include figure.liquid loading="lazy" path="assets/img/blog/pm_shift_relax.svg" alt="Three panels. A bead rests near the bottom of a parabola. The parabola shifts right and the bead is lifted vertically. The bead then slides down the new parabola along a wavy line." class="img-fluid rounded" zoomable=true caption="One step of the process. The height of the bead is its energy. The shift moves the bowl under a fixed bead and lifts it by the work \(U_{k+1}(\mathbf{x}_k) - U_k(\mathbf{x}_k)\). The relaxation moves the bead in a fixed bowl and exchanges heat with the surroundings." %}

In the figure, the bead sits on the left side of the bowl. When the bowl moves to the right, the wall of the bowl lifts the bead, so we spend a positive amount of work. The bead then slides toward the new bottom and gives this energy to the surroundings, so the heat it receives is negative.

Summing over all steps gives the total work and the total heat:

$$\begin{aligned}
W &= \sum_{k=0}^{K-1}\note{indigo}{\bigl[U_{k+1}(\mathbf{x}_k) - U_k(\mathbf{x}_k)\bigr]}{the bowl shifts}\\[2.8em]
Q &= \sum_{k=0}^{K-1}\note{rose}{\bigl[U_{k+1}(\mathbf{x}_{k+1}) - U_{k+1}(\mathbf{x}_k)\bigr]}{the bead relaxes}
\end{aligned}$$

The work is the energy we spend on changing the distribution, evaluated at the places where the bead happened to be. Together, work and heat account for the entire energy change of the bead, $$\Delta U = U_K(\mathbf{x}_K) - U_0(\mathbf{x}_0) = W + Q$$. This is the first law of thermodynamics.

### The path measure ratio

We can now write down how likely a path is in each film. Let $$T_{k+1}(\mathbf{x}_{k+1}\mid\mathbf{x}_k)$$ be the probability density of the relaxation in the bowl at position $$k+1$$. The forward process starts in equilibrium in the first bowl, and each shift is followed by a relaxation:

$$\begin{aligned}
&\mathcal{P}_F[\mathbf{x}_0,\ldots,\mathbf{x}_K]\\
&\quad = \note{gray}{p_0(\mathbf{x}_0)}{start}\note{teal}{\prod_{k=0}^{K-1} T_{k+1}(\mathbf{x}_{k+1}\mid\mathbf{x}_k)}{steps forward}
\end{aligned}$$

The reverse process starts in equilibrium in the last bowl. The bead relaxes from $$\mathbf{x}_K$$ to $$\mathbf{x}_{K-1}$$, then the bowl shifts back by one position, and so on:

$$\begin{aligned}
&\mathcal{P}_R[\mathbf{x}_0,\ldots,\mathbf{x}_K]\\
&\quad = \note{gray}{p_K(\mathbf{x}_K)}{start}\note{amber}{\prod_{k=0}^{K-1} T_{k+1}(\mathbf{x}_{k}\mid\mathbf{x}_{k+1})}{steps backward}
\end{aligned}$$

Each step uses the same relaxation in both processes, since a bead in a fixed bowl does not know where the bowl goes next. Only the direction of the move differs. How do the probabilities of the two directions compare? Here, we use that the bowl stands still during a relaxation. If the bead is in equilibrium in a fixed bowl, a film of it looks the same forward and backward. Moving from $$\mathbf{x}$$ to $$\mathbf{y}$$ is then as likely as moving from $$\mathbf{y}$$ to $$\mathbf{x}$$:

$$p_{k}(\mathbf{x})\,T_{k}(\mathbf{y}\mid\mathbf{x}) = p_{k}(\mathbf{y})\,T_{k}(\mathbf{x}\mid\mathbf{y})$$

This property is called *detailed balance*, and one can check it for the Gaussian relaxation above. It turns a ratio of two moves into a ratio of Boltzmann factors, which is the heat of the step:

$$\begin{aligned}
\frac{T_{k+1}(\mathbf{x}_{k+1}\mid\mathbf{x}_k)}{T_{k+1}(\mathbf{x}_k\mid\mathbf{x}_{k+1})} &= \frac{p_{k+1}(\mathbf{x}_{k+1})}{p_{k+1}(\mathbf{x}_k)}\\[6pt]
&= e^{-\beta[U_{k+1}(\mathbf{x}_{k+1})-U_{k+1}(\mathbf{x}_k)]}
\end{aligned}$$

Multiplying over all steps gives $$e^{-\beta Q}$$. It remains to compare the starting points. Writing $$p_k = e^{-\beta U_k}/Z_k$$ with the normalizer $$Z_k$$, the ratio of the two path measures is

$$\begin{aligned}
\ln\frac{\mathcal{P}_F}{\mathcal{P}_R} &= \note{gray}{\ln\frac{p_0(\mathbf{x}_0)}{p_K(\mathbf{x}_K)}}{starting points} - \note{gray}{\beta Q}{steps}\\[2.8em]
&= \beta\,\Delta U + \ln\frac{Z_K}{Z_0} - \beta Q\\[6pt]
&= \beta W + \ln\frac{Z_K}{Z_0}
\end{aligned}$$

The last line uses the first law. The heat has canceled, and only the work remains. To compare the two films, we never need the probability of a single step. We only need to record the work, up to one constant that is the same for every path.

### Comparing two states

What is this constant? It compares the normalizers of the first and the last equilibrium distribution. The question is not specific to the bead, so let $$\mathbf{x}$$ be the positions of all atoms in a system, and $$U(\mathbf{x})$$ its potential energy. In equilibrium, the positions follow the Boltzmann distribution

$$p(\mathbf{x}) = \frac{e^{-\beta U(\mathbf{x})}}{Z}, \qquad Z = \int e^{-\beta U(\mathbf{x})}\,d\mathbf{x}$$

From an ML perspective, this is an energy-based model with an intractable normalization constant $$Z$$. Each thermodynamic state specifies a distribution over molecular configurations. Its **free energy** is defined as $$F = -\beta^{-1}\ln Z$$. The value of $$F$$ for a single state is not very informative, since adding a constant to $$U$$ shifts it by the same constant. We are therefore interested in the difference between the free energies of two states.

> **Free energy difference.** For two states A and B,
>
> $$\Delta F = F_B - F_A = -\frac{1}{\beta}\ln\frac{Z_B}{Z_A}$$
{: .block-definition }

If $$\Delta F$$ is negative, B is the more stable state. For a drug, A and B can be the molecule in water and the molecule bound to its target, so the surroundings and hence the potential energy differ. For a protein, they can be the unfolded and the folded shapes. In this case, both states share the same potential energy, and a state is a region of configurations. We can still use the above definition by integrating only over the region, as if the energy were infinite outside it. For a crystal, they can be two ways to pack the same molecule.

With A as the first and B as the last position of the bowl, the constant $$\ln(Z_K/Z_0)$$ is $$-\beta\Delta F$$. Hence,

> **Path ratio of a driven system.**
>
> $$\ln\frac{\mathcal{P}_F}{\mathcal{P}_R} = \beta\,(W - \Delta F)$$
{: .block-lemma }

We call $$W-\Delta F$$ the **excess work**. In physics, it is also called the *dissipated work*. For our bowl, moving it changes neither its shape nor its height, so the normalizer stays the same and $$\Delta F = 0$$. All of the work is then excess.

### Telling the films apart

The excess work is a log likelihood ratio between a process and its reverse, which is what we were looking for. It should tell us the direction of time. The following figure shows how it accumulates along the path of each bead:

{% include animation.liquid path="assets/img/blog/pm_excess_work.webp" still="assets/img/blog/pm_excess_work-still.webp" alt="Films A and B with a running plot of excess work below each. In film A the beads trail behind the bowl and the average excess work climbs to about plus 3.2. In film B the beads run ahead and it sinks to about minus 3.4." caption="Excess work read off each film as it plays. Thin lines are the 36 beads shown above, and the thick line is their average. In film A, the bowl keeps lifting beads that trail behind, so the meter climbs. In film B, the beads run ahead and the bowl moves in under them, so the meter sinks. A few beads mislead us: their lines end on the wrong side of zero." %}

Why is the average negative in film B? In this simulation, we actually moved the bowl to the left and spent a positive amount of work on most beads. Playing a run backward turns every shift around, and with it the sign of the work. Even in film A, we occasionally observe a trajectory with negative work due to the randomness in the dynamics.

A large positive value means the film is almost certainly playing forward, a large negative value means backward, and zero means we cannot tell. If each film is equally likely to be the forward one, Bayes' rule turns the reading into a probability:

$$\Pr(\text{forward} \mid \text{path}) = \frac{1}{1 + e^{-\beta(W-\Delta F)}}$$

This is logistic regression with excess work as the only feature.

## Annealed Importance Sampling

Which properties of the bead did we use to derive the path measure ratio? We needed a path of distributions $$p_0,\ldots,p_K$$, a relaxation that leaves each of them unchanged, and a record of how much the energy changed in each shift. Nothing else was specific to a bead, or to physics. If we keep these three ingredients and replace the Boltzmann factors by any path of unnormalized densities, we obtain AIS.

### From the bead to any path of distributions

AIS connects two distributions by a path of unnormalized densities $$\hat{p}_0, \hat{p}_1, \ldots, \hat{p}_K$$, whose normalizers $$Z_k$$ we do not know. For the bead, $$\hat{p}_k = e^{-\beta U_k}$$. The forward process is the one from film A:

1. Draw $$\mathbf{x}_0 \sim p_0 = \hat{p}_0/Z_0$$. This is the bead in equilibrium in the first bowl.
2. For $$k = 0, \ldots, K-1$$, shift the density from $$\hat{p}_k$$ to $$\hat{p}_{k+1}$$ while the sample stays at $$\mathbf{x}_k$$. Then relax the sample by drawing $$\mathbf{x}_{k+1} \sim T_{k+1}(\cdot\mid\mathbf{x}_k)$$, where the MCMC kernel $$T_{k+1}$$ leaves $$p_{k+1}$$ invariant, i.e., samples from $$p_{k+1}$$ remain samples from $$p_{k+1}$$.
3. To obtain the weight of the run, record how much the density changed in each shift, and add up the logarithms:

$$\ln w = \sum_{k=0}^{K-1} \bigl[\ln \hat{p}_{k+1}(\mathbf{x}_k) - \ln \hat{p}_k(\mathbf{x}_k)\bigr]$$

The weight only changes during the shifts, just like the work. Inserting $$\ln\hat{p}_k = -\beta U_k$$ makes this exact:

> **The weight is work.** For the bead,
>
> $$\ln w = -\beta W$$
{: .block-lemma }

Running AIS therefore means moving a bowl and recording the work. In machine learning, we design the bowls ourselves, and they can have any shape.

The reverse process of AIS is the one from film B. It starts from the target $$p_K$$ and steps backward. For a general MCMC kernel, detailed balance may not hold, so a step backward uses the time reversal $$\tilde{T}_k$$ of the kernel, defined by

$$p_k(\mathbf{x})\,T_k(\mathbf{y}\mid\mathbf{x}) = p_k(\mathbf{y})\,\tilde{T}_k(\mathbf{x}\mid\mathbf{y})$$

With detailed balance, as for the bead or for a Metropolis step, $$\tilde{T}_k = T_k$$. There is one practical difference to the bead. We can move a real bowl back, but we usually cannot run the reverse process of AIS, since it starts from the samples we are looking for. However, the derivation only needs its probabilities. The same steps as for the bead give

$$\begin{aligned}
\ln\frac{\mathcal{P}_F}{\mathcal{P}_R} ={}& \ln\frac{p_0(\mathbf{x}_0)}{p_K(\mathbf{x}_K)}\\
&+ \sum_{k=0}^{K-1}\ln\frac{T_{k+1}(\mathbf{x}_{k+1}\mid\mathbf{x}_k)}{\tilde{T}_{k+1}(\mathbf{x}_k\mid\mathbf{x}_{k+1})}
\end{aligned}$$

where each ratio of kernels becomes a ratio of densities, and only the shifts remain:

> **Path measure ratio.**
>
> $$\begin{aligned}
> \text{AIS:}\quad \ln\frac{\mathcal{P}_F}{\mathcal{P}_R} &= \ln\frac{Z_K}{Z_0} - \ln w\\[4pt]
> \text{bead:}\quad \ln\frac{\mathcal{P}_F}{\mathcal{P}_R} &= \beta\,(W - \Delta F)
> \end{aligned}$$
{: .block-lemma }

The two lines are the same equation, with $$\ln w = -\beta W$$ and $$\ln(Z_K/Z_0) = -\beta\Delta F$$. This also explains the formula for the weight in the introduction, which looked different. The end over the start is $$e^{-\beta\Delta U}$$, and the steps back over the steps forward are $$e^{\beta Q}$$:

$$\begin{aligned}
w &= \note{gray}{e^{-\beta\Delta U}}{end over start}\times\note{gray}{e^{\beta Q}}{steps back over steps forward}\\[2.8em]
&= e^{-\beta(\Delta U - Q)} = e^{-\beta W}
\end{aligned}$$

### A small rare event

For the bowl, we knew from the start that $$Z_K/Z_0 = 1$$. In machine learning, this ratio is what we want to compute. Let us take an event whose probability we know, so that we can check the answer.

> **A small rare event.** Draw $$x$$ from a standard Gaussian $$p_0$$. What is the probability that $$x > 3$$? The exact answer is 0.00135, about 1 in 740.
{: .block-example }

Here, $$\hat{p}_K(x)$$ equals $$p_0(x)$$ for $$x > 3$$ and zero otherwise. Its normalizer $$Z_K$$ is the probability that we are looking for. Since $$p_0$$ is already normalized, $$Z_0 = 1$$.

The obvious approach is to draw samples and count how many exceed 3. This is an instance of importance sampling, which writes the ratio of two normalizers as an average over samples from $$p_0$$:

$$\frac{Z_K}{Z_0} = \left\langle \frac{\hat{p}_K(\mathbf{x})}{\hat{p}_0(\mathbf{x})}\right\rangle_{p_0}$$

The angle brackets denote an average. In our example, the ratio inside is 1 for a sample above 3 and 0 otherwise, so the average is the fraction of samples that count. In the language of the bowl, we jump to the last position in a single shift. Physicists use this estimate as well and call it *free energy perturbation* (<span id="cite-zwanzig1954"></span>[Zwanzig, 1954](#ref-zwanzig1954)).

The estimate is correct on average, but only one in 740 samples contributes to it. We need about 74,000 samples for a relative error of 10%. The cost grows as the inverse of the probability, so an event with probability one in a billion would need about 100 billion samples. The problem is that the samples from $$p_0$$ stay where $$p_0$$ is large and hardly ever reach the region above 3. This becomes worse in high dimensions, where two distributions can hardly overlap at all.

With AIS, we go from $$p_0$$ to $$p_K$$ through intermediate distributions, such that each one overlaps with the next. Instead of requiring $$x > 3$$ at once, we can penalize a sample for how far it falls short of 3, and increase the penalty step by step:

$$\begin{aligned}
&\hat{p}_k(x) = p_0(x)\,e^{-\lambda_k \max(3-x,\,0)},\\
&0 = \lambda_0 < \lambda_1 < \cdots < \lambda_K = \infty
\end{aligned}$$

Without a penalty, we have the original Gaussian. With an infinite penalty, nothing below 3 survives, which is our target.

{% include figure.liquid loading="lazy" path="assets/img/blog/pm_ais_bridge.svg" alt="Left: a wide teal bell curve at 0 and a narrow purple curve that starts sharply at 3. Sixty dots below the axis are samples from the teal curve, and none of them reaches 3. Right: the same two curves with three thin curves between them, marked lambda equals 1, 2 and 6, which move to the right and become narrow at 3." class="img-fluid rounded" zoomable=true caption="From the standard Gaussian \(p_0\) (teal) to the same Gaussian restricted to \(x > 3\) (purple, \(p_K\)). All curves are scaled to the same height. (a) Dots are 60 samples from \(p_0\). (b) Three distributions in between, for increasing values of the penalty \(\lambda\)." %}

In panel (a), none of the 60 samples from $$p_0$$ reaches the target $$p_K$$, which starts at 3. Panel (b) shows three of the distributions in between. As $$\lambda$$ grows, the distribution moves to the right and then piles up at 3. Each curve overlaps with the next one, so we never have to make a large jump.

This is our moving bowl again, except that it also changes its shape. With $$\beta = 1$$, the potential energy is $$U_k(x) = \frac{1}{2}x^2 + \lambda_k\max(3-x,\,0)$$ up to a constant, i.e., a bowl whose left wall becomes steeper at every shift and pushes the sample to the right. As the relaxation, we use one Metropolis step: propose a small random move and accept or reject it according to $$\hat{p}_{k+1}$$.

What is the work in this case? Increasing the penalty from $$\lambda_k$$ to $$\lambda_{k+1}$$ changes $$\ln w$$ by $$-(\lambda_{k+1}-\lambda_k)\max(3-x_k,\,0)$$. A run pays at every shift for how far it falls short of 3 at that moment, just as a bead costs more work the further it lags behind. It pays nothing while it is above 3. The last shift makes the penalty infinite, so the weight becomes zero for every run that is still below 3.

One Metropolis step is far too short to reach equilibrium, so the samples lag behind the path of distributions, like the beads in film A. How can we still get the right probability from them?

## Non-Equilibrium Equalities

So far, we looked at the ratio of a single path. It contains one constant that we do not know, which is $$\Delta F$$ for a physical system and $$\ln(Z_K/Z_0)$$ for AIS. To find it, we use many runs. Each of the following results is one way to combine them, and each one holds for the bead and for AIS alike.

### Jarzynski's equality

Recall that the ratio of two normalized distributions averages to one: averaging $$\mathcal{P}_R/\mathcal{P}_F$$ over forward paths gives the total probability of $$\mathcal{P}_R$$. Writing $$\langle\cdot\rangle_F$$ for an average over forward paths, and inserting $$\mathcal{P}_R/\mathcal{P}_F = e^{-\beta(W-\Delta F)} = w/(Z_K/Z_0)$$, we obtain

> **AIS and Jarzynski's equality.**
>
> $$\langle w \rangle_F = \frac{Z_K}{Z_0} \quad\Longleftrightarrow\quad \langle e^{-\beta W}\rangle_F = e^{-\beta \Delta F}$$
{: .block-lemma }

The left side says that the weight of AIS is unbiased. The right side is Jarzynski's equality. They are the same statement, written once with densities and once with energies.

What I find interesting about this result is that we can estimate an equilibrium quantity using trajectories that can be arbitrarily far from equilibrium. It holds regardless of the number of steps $$K$$ and of how well each step relaxes. We only need a start in equilibrium, relaxations that leave their distributions invariant, and forward paths that can reach every path of the reverse process.

Let us check it on the bowl, where $$\Delta F = 0$$. Jarzynski's equality then says that $$e^{-\beta W}$$ averages to one, however fast we move. Most beads lag behind, so most runs have positive work, and $$e^{-W}$$ is well below one. A few runs with negative work, where the bead happened to be ahead of the bowl, make up for them.

The weights also repair the lag. The last frame of film A did not show the target $$p_K$$, but the last frame of film B did. Weighting the forward paths by $$w$$ and normalizing gives $$\mathcal{P}_R$$, whose last point follows $$p_K$$. Hence, for any function $$f$$ of the last point,

$$\frac{\langle w\,f(\mathbf{x}_K)\rangle_F}{\langle w\rangle_F} = \langle f\rangle_{p_K}$$

With a finite number of runs, both averages are estimates, which become accurate as we add more runs. Let us see this on the rare event, where the penalty grows over 100 steps:

{% include figure.liquid loading="lazy" path="assets/img/blog/pm_ais_paths.svg" alt="Left: 24 jagged paths start around 0 and climb to around 3 over 100 steps. A few are drawn thick, and those that end below 3 are gray. Middle: the histogram of the last points is centered at 3 and does not match the target curve, which starts at 3. Right: the weighted histogram matches the target curve." class="img-fluid rounded" zoomable=true caption="AIS for the event \(x > 3\) with 100 steps. Left: 24 runs. The width of a line shows the final weight of the run, and gray runs have weight zero. Middle and right: the last points of 200,000 runs, before and after weighting. The dark curve is the exact target \(p_K\)." %}

In the left panel, the horizontal axis is the step $$k$$, and the vertical axis is the position $$x$$. The runs climb toward 3 as the penalty grows. The runs that climb early pay little and end up with a large weight, while those that stay behind for long have thin lines. About half of the runs are still below 3 at the end, and they are drawn in gray. The middle panel shows where all runs end if we count each of them equally. This is clearly not the target. In the right panel, each run counts in proportion to its weight, and the histogram follows the exact density.

The average weight of the 200,000 runs is 0.00133, compared to the exact probability of 0.00135. With only 1,000 runs, the relative error would be about 13%, compared to 86% for counting 1,000 samples. Each run takes 100 steps, so there is no real gain for an event as common as 1 in 740. AIS pays off for rarer events, where counting becomes hopeless.

### The second law

Unbiased does not mean accurate. How far from the answer is a typical run? The average of $$e^{-\beta W}$$ does not tell us, since a few runs with a large weight can dominate it. We therefore average the work itself, i.e., the logarithm of the weight. Averaging the path measure ratio over forward paths gives the KL divergence between the two path measures, which is never negative:

> **The second law and the ELBO gap.**
>
> $$\begin{aligned}
> \beta\bigl(\langle W\rangle_F - \Delta F\bigr) &= \mathrm{KL}(\mathcal{P}_F\,\Vert\,\mathcal{P}_R) \ge 0\\[4pt]
> \ln\frac{Z_K}{Z_0} - \langle\ln w\rangle_F &= \mathrm{KL}(\mathcal{P}_F\,\Vert\,\mathcal{P}_R) \ge 0
> \end{aligned}$$
{: .block-lemma }

In physics, the first line is the second law of thermodynamics, $$\langle W\rangle_F \ge \Delta F$$, with an exact expression for the gap. In machine learning, $$\langle\ln w\rangle_F$$ is the evidence lower bound (ELBO), and the second line is the gap in the bound. The gap of the ELBO is the average excess work.

The second law gives another meaning to the free energy difference: $$\Delta F$$ is the work needed to change the first distribution into the last one, and no way of moving the bowl can do it with less on average. The excess work is what we spend beyond this. To see the difference between the two, suppose that we also raise the bowl by a height $$h$$ while moving it. The work increases by $$h$$ for every run, and so does $$\Delta F$$. This part is needed, and the excess work stays the same. Moving the bowl sideways, on the other hand, needs no work at all. Whatever we spend on it is excess, and we spend it only because the beads lag behind.

For the rare event, the last shift sets the weight of some runs to zero, so the ELBO is $$-\infty$$. If we stop just before it, at a penalty of $$\lambda = 6$$, the exact value of $$\ln(Z_K/Z_0)$$ is $$-5.91$$ and the ELBO is $$-7.55$$. The two path measures are thus $$1.64$$ nats apart.

### Effect of the speed of the bowl

How can we reduce the excess work? It comes from the lag, so we should give the beads more time to catch up. We keep the distance $$L$$ and the relaxation after each shift the same, and move the bowl in more and smaller steps. In the language of AIS, we use more intermediate distributions.

For our bead, we can compute the average work exactly for $$\beta = 1$$. Let $$\ell_k$$ be the average distance by which the beads lag behind the center, with $$\ell_0 = 0$$. A shift increases it by $$\delta$$, and the relaxation shrinks it by a factor of $$e^{-\tau}$$:

$$\ell_{k+1} = e^{-\tau}(\ell_k + \delta)$$

During a shift, the average distance grows from $$\ell_k$$ to $$\ell_k+\delta$$, and the energy we spend is $$\delta$$ times the value halfway, $$\ell_k + \delta/2$$. Summing over the steps gives

$$\langle W\rangle_F = \sum_{k=0}^{K-1}\delta\,\Bigl(\ell_k + \frac{\delta}{2}\Bigr)$$

We compare a fast bowl with $$K = 30$$ steps, which is the speed of the films, and a slow bowl with $$K = 600$$ steps. The fast bowl costs $$3.31$$ on average, and the slow bowl costs only $$0.43$$.

{% include figure.liquid loading="lazy" path="assets/img/blog/pm_path_ensembles.svg" alt="Position against time for many bead paths. With a fast bowl, the mean forward path falls below the dashed bowl center and the mean reversed path rises above it. With a slow bowl, all three curves nearly coincide." class="img-fluid rounded" zoomable=true caption="Forward paths (teal) and reversed films (amber), with their exact means as thick lines. The shaded areas lie between the means and the bowl center. When the bowl moves fast, the means separate on either side of the center. When it moves slowly, the two ensembles are almost the same." %}

The position is on the vertical axis. Since the steps add up to $$L = 3$$, the average work is $$3$$ times the average distance to the center. This distance is $$1.10$$ for the fast bowl and $$0.14$$ for the slow one, which gives the two numbers above. By the second law, they are also the KL divergences between the forward and the reverse process, i.e., 3.31 and 0.43 nats. If the bowl moves fast, the beads are always catching up, and the two path measures separate. If it moves slowly, the beads stay close to equilibrium at every moment, and equilibrium has no arrow of time. A path with the average work of the fast bowl is forward with probability $$0.96$$. For the slow bowl, the probability is $$0.61$$, and we are close to guessing.

Is it also enough to relax for longer after each shift? It is not. Consider a single shift from $$\mathcal{N}(0,1)$$ to $$\mathcal{N}(m,1)$$. Its weight $$\ln w = mx_0 - m^2/2$$ varies from run to run, no matter how well we relax afterward. The gap closes only if every run has the same weight, and for this we need many small shifts.

### Sorting paths by work: Crooks' theorem

Both Jarzynski's equality and the second law are about averages. Can we say something about the entire distribution of the work, which is what we observe when we repeat an experiment many times? Since the path ratio depends on the path only through $$W$$, we can group all paths with the same work.

Here, we need to be careful about the sign of the work in the reverse process. Let $$P_F(W)$$ be the distribution of the work in the first simulation, and let $$P_R(W)$$ be the distribution of the work we spend in the second simulation, when we actually move the bowl to the left. Film B plays this simulation backward, which flips the sign of the work. Hence, a film B with work $$W$$ comes from a simulation with work $$-W$$, and the readings of film B are distributed as $$P_R(-W)$$. Grouping the paths then gives (<span id="cite-crooks1999"></span>[Crooks, 1999](#ref-crooks1999))

> **Crooks' fluctuation theorem.**
>
> $$\frac{P_F(W)}{P_R(-W)} = e^{\beta(W-\Delta F)}$$
{: .block-lemma }

The two distributions cross exactly at $$W = \Delta F$$, where the film gives no hint about its direction.

{% include figure.liquid loading="lazy" path="assets/img/blog/pm_work_distributions.svg" alt="Two panels of bell-shaped work distributions, forward in teal and reversed in amber. For the fast bowl they are wide and far apart. For the slow bowl they are narrow and mostly overlap. In both panels they cross at the free-energy difference." class="img-fluid rounded" zoomable=true caption="Work distributions for the bead. Histograms are simulations and curves are the exact Gaussians. The two always cross at \(\Delta F\). Moving slowly brings them together." %}

Crooks' theorem also tells us which runs carry the average in Jarzynski's equality. Multiplying $$P_F(W)$$ by the normalized weight $$e^{-\beta(W-\Delta F)}$$ gives $$P_R(-W)$$, the amber curve. The runs that matter are the forward runs that look like typical reversed films. For the fast bowl, the amber curve is centered at $$W = -3.31$$, and only about one forward run in 200 has work this low. This is why an unbiased estimate can still be hard to obtain.

The same holds for AIS. When the gap is large, most runs have a weight far below $$Z_K/Z_0$$, and a few runs with a large weight dominate the average. This is the overlap problem of the single jump again. It has moved from single points to paths: now the forward paths must overlap with the reverse ones.

We have now used the same path ratio in three ways. Averaging it (upside down) gave Jarzynski's equality and the unbiasedness of AIS, averaging its logarithm gave the second law and the ELBO gap, and sorting the paths by its value gave Crooks' theorem.

How can we make the forward paths overlap better with the reverse ones? We can move slowly, which costs time. We can also run both processes and find where the work distributions cross. The best way to do so amounts to the logistic regression from above, with $$\Delta F$$ as the unknown bias (<span id="cite-shirts2003"></span>[Shirts et al., 2003](#ref-shirts2003)). Or we can change the dynamics so that the two processes agree, which is where learning comes in.

## The Path Ratio in Continuous Time

Once we learn the dynamics, our derivation no longer applies. It assumed that each relaxation leaves a known distribution exactly invariant, which is what made the steps cancel. The processes in generative modeling have learned drifts, and we do not know any distribution that they leave invariant. They are also usually written in continuous time, where the distribution and the sample move at the same time. We therefore need a path measure ratio that only uses the drifts of the two processes.

### From chains to stochastic differential equations

Let us first describe the bead without steps. We move the bowl in more and more steps and relax for a shorter and shorter time $$\tau$$ after each of them, such that the total time $$T = K\tau$$ stays the same. In the limit, the center of the bowl $$\mathbf{c}(t)$$ moves at constant speed by a distance $$L$$ over the time $$T$$, and the relaxation becomes a stochastic differential equation.

> **Bead in a smoothly moving bowl.** With $$U(\mathbf{x},t) = \frac{1}{2}\lVert\mathbf{x}-\mathbf{c}(t)\rVert^2$$ and inverse temperature $$\beta$$,
>
> $$d\mathbf{x} = -\nabla U(\mathbf{x},t)\,dt + \sqrt{2/\beta}\;d\mathbf{w}$$
>
> The bead starts in equilibrium, $$\mathbf{x}(0) \sim p_0 \propto e^{-\beta U(\cdot,0)}$$. The figures use $$\beta = 1$$ and $$L = 3$$.
{: .block-example }

The drift pulls the bead toward the center, and the noise makes it jitter. To cover learned drifts as well, we consider a general process with drift $$\mathbf{a}(\mathbf{x},t)$$ and constant noise strength $$\sigma$$. For the bead, $$\mathbf{a} = -\nabla U$$ and $$\sigma^2 = 2/\beta$$. Over a small step $$\Delta t$$, it moves by

$$\begin{aligned}
&\mathbf{x}_{k+1} = \mathbf{x}_k + \mathbf{a}_k\,\Delta t + \sigma\sqrt{\Delta t}\,\mathbf{z},\\
&\mathbf{z}\sim\mathcal{N}(\mathbf{0},I)
\end{aligned}$$

where $$\mathbf{a}_k$$ is the drift at $$\mathbf{x}_k$$. This is a chain with Gaussian kernels, so we can write down the density of a path $$\mathbf{x}_0,\ldots,\mathbf{x}_K$$ in $$d$$ dimensions. With $$\Delta\mathbf{x}_k = \mathbf{x}_{k+1}-\mathbf{x}_k$$,

$$\begin{aligned}
\ln\mathcal{P}_F ={}& \ln p_0(\mathbf{x}_0) - \sum_{k=0}^{K-1}\frac{\lVert\Delta\mathbf{x}_k - \mathbf{a}_k\Delta t\rVert^2}{2\sigma^2\Delta t}\\
&- \frac{Kd}{2}\ln(2\pi\sigma^2\Delta t)
\end{aligned}$$

Can we let $$\Delta t$$ go to zero and obtain the density of a continuous path? Unfortunately, we cannot. In the sum, the squared move is about as large as $$\sigma^2\Delta t$$, so every step adds a number of order one, and the number of steps $$K$$ grows without bound. The last term diverges as well. A single continuous path has no density.

However, we only need the *ratio* of two path measures. This is the same situation as in importance sampling, where we need $$p(\mathbf{x})/q(\mathbf{x})$$ and not $$p$$ and $$q$$ individually. If the two processes have the same noise strength, the diverging terms are the same in both and cancel. In probability theory, the resulting ratio is called the **Radon-Nikodym derivative** and written as $$d\mathcal{P}/d\mathcal{Q}$$. It reweights averages over paths, just like a ratio of densities:

$$\langle f\rangle_{\mathcal{P}} = \left\langle \frac{d\mathcal{P}}{d\mathcal{Q}}\,f\right\rangle_{\mathcal{Q}}$$

### Two processes in the same direction: Girsanov's theorem

In the simplest case, both processes run forward from the same initial distribution, one with drift $$\mathbf{a}$$ and one with drift $$\tilde{\mathbf{a}}$$. For one step, the normalizers of the two Gaussian kernels cancel, and so does $$\lVert\Delta\mathbf{x}_k\rVert^2$$ when we expand the squares:

$$\begin{aligned}
&\frac{\lVert\Delta\mathbf{x}_k-\tilde{\mathbf{a}}_k\Delta t\rVert^2 - \lVert\Delta\mathbf{x}_k-\mathbf{a}_k\Delta t\rVert^2}{2\sigma^2\Delta t}\\[8pt]
&\qquad = \frac{(\mathbf{a}_k-\tilde{\mathbf{a}}_k)\cdot\Delta\mathbf{x}_k}{\sigma^2} - \frac{\lVert\mathbf{a}_k\rVert^2-\lVert\tilde{\mathbf{a}}_k\rVert^2}{2\sigma^2}\,\Delta t
\end{aligned}$$

What remains has a limit. Summing over the steps, the first term becomes an [Itô integral](/blog/2026/ito-calculus/#ito-integral), since the drifts are evaluated at the start of each step, and the second becomes an ordinary integral.

> **Girsanov's theorem.**
>
> $$\begin{aligned}
> \ln\frac{d\mathcal{P}^{\mathbf{a}}}{d\mathcal{P}^{\tilde{\mathbf{a}}}} ={}& \frac{1}{\sigma^2}\int_0^T(\mathbf{a}-\tilde{\mathbf{a}})\cdot d\mathbf{x}\\
> &- \frac{1}{2\sigma^2}\int_0^T\bigl(\lVert\mathbf{a}\rVert^2-\lVert\tilde{\mathbf{a}}\rVert^2\bigr)dt
> \end{aligned}$$
{: .block-lemma }

Our derivation explains where the formula comes from. That the limit exists and gives a valid density ratio requires regularity conditions on the drifts, which I will assume from now on.

As a check, let $$a = 2$$, $$\tilde{a} = 1$$, and $$\sigma = 1$$ in one dimension, starting from $$x(0)=0$$ and running until $$T = 1$$. The formula gives $$x(1) - 3/2$$. The two processes end at $$\mathcal{N}(2,1)$$ and $$\mathcal{N}(1,1)$$, and the log ratio of these two densities is $$x(1) - 3/2$$ as well. For constant drifts, the end point contains all the evidence.

How different are the two processes on average? Under the first process, $$d\mathbf{x} = \mathbf{a}\,dt + \sigma\,d\mathbf{w}$$, and the noise averages to zero. Inserting this into the formula gives

$$\mathrm{KL}(\mathcal{P}^{\mathbf{a}}\,\Vert\,\mathcal{P}^{\tilde{\mathbf{a}}}) = \frac{1}{2\sigma^2}\int_0^T\bigl\langle\lVert\mathbf{a}-\tilde{\mathbf{a}}\rVert^2\bigr\rangle\,dt$$

So the KL divergence between two path measures is a squared error between their drifts. We will use this to train diffusion models.

### Two processes in opposite directions

Girsanov's theorem compares two processes that run in the same direction. For the bead and for AIS, however, the second process starts from the last distribution and runs backward. Let the forward process start from $$\mu$$ with drift $$\mathbf{a}$$, and let the reverse process start from $$\nu$$ at time $$T$$ and step backward with drift $$\mathbf{b}$$:

$$\begin{aligned}
\mathbf{x}_{k+1} &= \mathbf{x}_k + \mathbf{a}_k\,\Delta t + \sigma\sqrt{\Delta t}\,\mathbf{z}\\
\mathbf{x}_{k} &= \mathbf{x}_{k+1} - \mathbf{b}_{k+1}\,\Delta t + \sigma\sqrt{\Delta t}\,\mathbf{z}'
\end{aligned}$$

The minus sign is there because the process moves toward smaller times. The calculation is the same as before. The log ratio of the two kernels is

$$\frac{\lVert\Delta\mathbf{x}_k-\mathbf{b}_{k+1}\Delta t\rVert^2 - \lVert\Delta\mathbf{x}_k-\mathbf{a}_k\Delta t\rVert^2}{2\sigma^2\Delta t}$$

and $$\lVert\Delta\mathbf{x}_k\rVert^2$$ cancels again. There are two differences. The processes start at opposite ends, so the ratio of their starting distributions remains. Also, the forward drift is evaluated at the start of each step, but the reverse drift is evaluated at its end, since this is where the reverse process comes from. Summing over the steps gives the formula used by [Vargas et al. (2024)](#ref-vargas2024):

> **Forward-backward ratio.**
>
> $$\begin{aligned}
> \ln\frac{d\mathcal{P}_F}{d\mathcal{P}_R} ={}& \ln\frac{\mu(\mathbf{x}(0))}{\nu(\mathbf{x}(T))}\\
> &+ \note{teal}{\frac{1}{\sigma^2}\int_0^T\Bigl(\mathbf{a}\cdot\overrightarrow{d\mathbf{x}} - \tfrac{1}{2}\lVert\mathbf{a}\rVert^2dt\Bigr)}{forward process}\\[2.8em]
> &- \note{amber}{\frac{1}{\sigma^2}\int_0^T\Bigl(\mathbf{b}\cdot\overleftarrow{d\mathbf{x}} - \tfrac{1}{2}\lVert\mathbf{b}\rVert^2dt\Bigr)}{reverse process}
> \end{aligned}$$
{: .block-lemma }

The arrows say where each step evaluates the drift: $$\overrightarrow{d\mathbf{x}}$$ at its start, as in an Itô integral, and $$\overleftarrow{d\mathbf{x}}$$ at its end. This matters because the drift changes along a jittery path, and the difference does not vanish for small steps.

This is the counterpart of the path measure ratio from before. It also consists of a ratio of endpoints and a ratio of steps, but we did not need any invariant distribution to derive it.

### Recovering the work

Does this general ratio agree with what we found for the bowl? The forward bead has the drift $$\mathbf{a} = -\nabla U$$. The reverse process starts from the equilibrium distribution of the last bowl, and then the bowl moves back. The bead slides downhill as well, but backward in time, so $$\mathbf{b} = +\nabla U$$. We insert both drifts and $$\sigma^2 = 2/\beta$$ into the forward-backward ratio. The squared drifts are equal and cancel. The two remaining integrals evaluate $$\nabla U$$ at the start and at the end of each step. Their average is the Stratonovich integral, which is written with the symbol $$\circ$$:

$$-\frac{\beta}{2}\int_0^T\nabla U\cdot\bigl(\overrightarrow{d\mathbf{x}}+\overleftarrow{d\mathbf{x}}\bigr) = -\beta\int_0^T\nabla U\circ d\mathbf{x}$$

What does this integral mean? Unlike the Itô integral, the Stratonovich integral obeys the ordinary chain rule. The energy of the bead therefore changes for two reasons:

$$dU = \note{indigo}{\partial_tU\,dt}{work} + \note{rose}{\nabla U\circ d\mathbf{x}}{heat}$$

The first term is the change due to the movement of the bowl while the bead stays in place, and the second is the change due to the movement of the bead. This is the first law of thermodynamics again, and shift and relax now happen at the same time. The sum over shifts has become an integral over time:

$$W = \int_0^T\partial_tU(\mathbf{x}(t),t)\,dt$$

For our bowl, $$\partial_t U = \dot{\mathbf{c}}\cdot(\mathbf{c}-\mathbf{x})$$, i.e., the speed of the bowl times how far the bead lags behind its center. This is the limit of the discrete work, where each shift costs its size times the distance to the center.

Since the speed is constant, we can read the work off a plot of the path. Draw the position of the bead and the center of the bowl against time. The work is the speed times the area between the two curves, where the area counts as negative while the bead is ahead:

{% include animation.liquid path="assets/img/blog/pm_work_area.webp" still="assets/img/blog/pm_work_area-still.webp" alt="Left: a jagged bead path and the dashed straight line of the bowl center. The area between them is amber while the bead is ahead and teal once it falls behind. Right: the work so far first sinks to about minus 1 and then climbs to 2.83." caption="Work of a single run with \(T=1\). Left: the bead (solid) and the center of the bowl (dashed). The area between them is teal while the bead is behind the center and amber while it is ahead. Right: the work up to the current time. Time is measured in units of \(T\), so the speed is \(L = 3\)." %}

This bead starts ahead of the center. The bowl moves in under it, so its energy decreases and the work is negative at first. After about a third of the time, the bowl overtakes the bead and starts to lift it. At the end, the teal area is $$1.31$$ and the amber area is $$0.37$$, so the work is $$3\times(1.31-0.37)=2.83$$.

It remains to add up the terms. The steps contribute $$-\beta$$ times the heat, which is $$-\beta(\Delta U - W)$$. The equilibrium distributions at the two ends contribute $$\beta(\Delta U - \Delta F)$$. The energy change $$\Delta U$$ cancels, and we obtain

> **Path ratio of a driven system in continuous time.**
>
> $$\ln\frac{d\mathcal{P}_F}{d\mathcal{P}_R} = \beta\,(W-\Delta F)$$
{: .block-lemma }

This is the same expression as for the bowl that moves in steps. Jarzynski's equality, the second law, and Crooks' theorem only used this expression, so they hold in continuous time as well. The following figure checks it on simulated paths of the bowl, where $$\beta = 1$$ and $$\Delta F = 0$$, so the ratio should be equal to the work.

{% include figure.liquid loading="lazy" path="assets/img/blog/pm_refinement.svg" alt="Left: five rows, each showing the position of a bead relative to the bowl center over time, with teal area below zero and amber area above. Right: the log ratio of the five paths against the number of steps from 2 to 1024. The curves flatten out at five different values, each marked by a bar with its work, from 5.6 down to minus 0.7." class="img-fluid rounded" zoomable=true caption="Five paths of the bead for \(T = 1\), sorted by their work. (a) Position of the bead relative to the center of the bowl. Teal area adds to the work and amber area subtracts from it. (b) The log ratio of the forward and the reverse process, computed with more and more steps. The dark bars mark the work \(W\) from the areas in (a)." %}

We simulated five paths once with very small steps. Panel (a) shows how far each bead is from the center of the bowl, which gives its work as an area. For panel (b), we looked at the same paths on coarser time grids and computed the ratio from the Gaussian kernels above, without using the work at all. The density of a single path has no limit. For path 1, $$\ln\mathcal{P}_F$$ is $$-8$$ with 16 steps, $$91$$ with 128 steps, and $$1717$$ with 1024 steps. In the ratio, the growing terms cancel, and each path settles at its own value, which is its work. Path 1 falls behind and stays there, so its work is large. Path 5 is ahead of the bowl for more than half of the time, so its work is negative.

The average work has a simple form in this limit. The mean lag $$\ell(t)$$ follows $$\ell' = L/T - \ell$$ with $$\ell(0) = 0$$, i.e., $$\ell(t) = \frac{L}{T}(1 - e^{-t})$$. Multiplying it by the speed and integrating over time gives

$$\langle W \rangle_F = \frac{L^2}{T^2}\bigl(T - 1 + e^{-T}\bigr)$$

For $$T=1$$ and $$T=20$$, this is $$3.31$$ and $$0.43$$. These are the numbers that we found for 30 and 600 steps with $$\tau = 1/30$$, so our steps were already small enough.

### When the ratio is one: Nelson's relation

For the bowl, we took the reverse process as given and read the excess work off the ratio. We can also turn this around. The forward-backward ratio holds for any reverse process with the same noise strength, so which one cannot be told apart from the forward process? The ratio then has to be one on every path. This is the case for exactly one choice (<span id="cite-nelson1967"></span>[Nelson, 1967](#ref-nelson1967)):

> **Nelson's relation.** Let $$\rho_t$$ be the density of the forward process at time $$t$$. Then $$\mathcal{P}_F = \mathcal{P}_R$$ if and only if $$\nu = \rho_T$$ and
>
> $$\mathbf{b} = \mathbf{a} - \sigma^2\nabla\ln\rho_t$$
{: .block-lemma }

This is the exact time reversal of a process, even if it is far from equilibrium. We will see that this is how a diffusion model generates data.

Note that this exact reversal is in general not the process in which we move the bowl back, which has $$\mathbf{b} = +\nabla U$$. When do the two reverse processes agree? If the forward bead stays in equilibrium throughout, then $$\rho_t\propto e^{-\beta U}$$, and Nelson's relation with $$\sigma^2 = 2/\beta$$ gives $$\mathbf{b} = -\nabla U + 2\nabla U = +\nabla U$$. If the bead lags behind, the two processes differ, and the excess work tells us by how much.

## Diffusion Models: Learning the Reverse Process

How does this discussion relate to diffusion models? So far, both the forward and the reverse process were given. In a diffusion model, we specify the forward process and learn the reverse process. The forward process starts from a data point and gradually perturbs it with noise,

$$d\mathbf{x} = \mathbf{f}(\mathbf{x},t)\,dt + g(t)\,d\mathbf{w}, \qquad \mathbf{x}(0)\sim p_0 = p_{\text{data}}$$

until almost only noise is left at time $$T$$. Its path measure is $$\mathcal{P}_F$$. To generate data, we need a process that starts from noise and runs from $$t=T$$ back to $$t=0$$. We would like its path measure to be the same as $$\mathcal{P}_F$$, since its end points are then distributed like the data.

Unlike the bead, the noised samples have no separate target that they lag behind. From now on, $$p_t$$ denotes the density of the noised samples themselves, i.e., the role played by $$\rho_t$$ for the bead.

### Two reverse processes to compare

We already know which reverse process has the path measure $$\mathcal{P}_F$$. It is given by Nelson's relation, with $$\mathbf{a} = \mathbf{f}$$ and $$\sigma = g(t)$$. The process starts from $$\mathbf{x}(T)\sim p_T$$ and steps backward with the drift

$$\mathbf{b} = \mathbf{f} - g^2\nabla\ln p_t$$

This is the reverse-time SDE of diffusion models (<span id="cite-anderson1982"></span>[Anderson, 1982](#ref-anderson1982)). The [Fokker-Planck post](/blog/2026/fokker-planck-equation/) showed that it has the right density at every time. Nelson's relation is a stronger statement, since it is about the distribution over whole paths.

We cannot run this process, since we know neither $$p_T$$ exactly nor the score $$\nabla\ln p_t$$. The model $$\mathcal{P}_\theta$$ therefore makes two replacements. It starts from a simple prior $$\pi$$ instead of $$p_T$$, and it uses a network $$\mathbf{s}_\theta(\mathbf{x},t)$$ instead of the score:

$$\mathbf{b}_\theta = \mathbf{f} - g^2\,\mathbf{s}_\theta$$

### The path KL is score matching

How much do the two replacements change the path measure? We now have two processes that run in the same direction, from noise to data, with the same noise strength. This is the setting of Girsanov's theorem, which gave us the KL divergence as a squared error between the drifts, divided by twice the squared noise strength. Here, the drifts differ by $$g^2(\nabla\ln p_t - \mathbf{s}_\theta)$$, so the integrand is

$$\frac{\lVert g^2(\nabla\ln p_t - \mathbf{s}_\theta)\rVert^2}{2g^2} = \frac{g^2}{2}\,\lVert\nabla\ln p_t-\mathbf{s}_\theta\rVert^2$$

The two processes also start from different distributions, which adds one more term.

> **Path KL of a diffusion model.**
>
> $$\begin{aligned}
> \mathrm{KL}(\mathcal{P}_F\,\Vert\,\mathcal{P}_\theta) ={}& \note{gray}{\mathrm{KL}(p_T\,\Vert\,\pi)}{prior}\\[2.8em]
> &+ \note{gray}{\int_0^T \frac{g^2}{2}\,\mathbb{E}_{p_t}\lVert\nabla\ln p_t-\mathbf{s}_\theta\rVert^2\,dt}{score matching}
> \end{aligned}$$
{: .block-lemma }

The integral is a score matching loss. In the end, however, we care about the generated samples and not about the paths that led to them. The path KL controls this as well. If we only look at the end point of a path and ignore the rest, the two processes cannot become easier to tell apart, so

$$\mathrm{KL}(p_{\text{data}}\,\Vert\,p_\theta) \le \mathrm{KL}(\mathcal{P}_F\,\Vert\,\mathcal{P}_\theta)$$

This is how a regression on scores becomes a bound on the likelihood (<span id="cite-songml2021"></span>[Song et al., 2021](#ref-songml2021)). The following figure shows the effect of the two replacements on the samples.

{% include animation.liquid path="assets/img/blog/pm_diffusion_reverse.webp" still="assets/img/blog/pm_diffusion_reverse-still.webp" alt="Three looping panels in which a cloud of Gaussian noise gathers into a two-armed spiral. The first two panels end in the same sharp spiral. The third ends in a blurred, thick spiral." caption="All panels run from \(t = T\) to \(t = 0\). Left: the noising process, shown in reverse time. Middle: samples generated from noise with the exact score. Right: samples generated with the score of a blurred spiral, as if the network could not resolve the arms. The first two have the same path measure up to the small mismatch at \(t = T\). The third does not, and the path KL measures by how much. It is about 0.7 nats, which corresponds to odds of about two to one per path. A single path is weak evidence, although the whole cloud is clearly different." %}

The middle panel replaces only the distribution at $$t = T$$ and still ends in the sharp spiral of the left panel. The right panel also replaces the score, and the arms become blurred. This is the error that the score matching term measures.

Two remarks connect this loss to practice. The true score is unknown, but denoising score matching replaces it with the score of $$p(\mathbf{x}_t\mid\mathbf{x}_0)$$. At each time, this changes the loss only by a constant that does not depend on the model. Since this constant can grow without bound as $$t\to 0$$, we typically start the integral at a small positive time. Also, the bound requires the weight $$g^2/2$$. The simplified loss of DDPM (<span id="cite-ho2020"></span>[Ho et al., 2020](#ref-ho2020)) uses a different weight over time. It has the same ideal solution, but it is no longer this KL.

### Importance weights and the ELBO

Diffusion models are often introduced through an ELBO instead of a path KL. How is it related to the ELBO of AIS? Fix a data point $$\mathbf{x}_0$$ and define the weight

$$w = \frac{\mathcal{P}_\theta(\mathbf{x}_0,\ldots,\mathbf{x}_K)}{\mathcal{P}_F(\mathbf{x}_1,\ldots,\mathbf{x}_K\mid\mathbf{x}_0)}$$

Its average over noising paths is the model likelihood $$p_\theta(\mathbf{x}_0)$$, just as the average of $$e^{-\beta W}$$ was a ratio of normalizers. The average of $$\ln w$$ is a lower bound on $$\ln p_\theta(\mathbf{x}_0)$$, just as the average work was a bound on $$\Delta F$$. Noising plays the part of the moving bowl, and the learned process plays the part of the bowl moved back. The gap in the bound was the average excess work. Here it is the KL divergence between two distributions over the noisy states given the same $$\mathbf{x}_0$$, i.e., $$\mathcal{P}_F(\cdot\mid\mathbf{x}_0)$$ and $$\mathcal{P}_\theta(\cdot\mid\mathbf{x}_0)$$. This is not yet the path KL in the box above, which also compares the distributions of $$\mathbf{x}_0$$. We obtain it by averaging the gap over the data and adding $$\mathrm{KL}(p_{\text{data}}\,\Vert\,p_\theta)$$.

Note that the interpretation of $$-\ln w$$ as physical work was specific to the thermodynamic setting. The derivation of the bound only required the two distributions over trajectories.

## Learning Both Processes: Samplers and GFlowNets

Suppose now that we have no data, only an unnormalized density $$\hat{p}_K$$ to sample from. This is the setting of AIS, and of molecular simulation. We can again learn, but this time we may also change the forward process.

### Carrying the beads

To see what a better forward process looks like, let us return to the bowl. The beads lag because only the noise and the slope of the bowl move them. What if we also push each bead with the velocity of the bowl?

{% include animation.liquid path="assets/img/blog/pm_escorted.webp" still="assets/img/blog/pm_escorted-still.webp" alt="Two looping films of a bowl sliding right. On the left, the beads trail behind the bottom of the bowl. On the right, the beads stay centered in the bowl as it moves." caption="The same bowl and the same speed, without and with a push. On the right, every bead receives the extra drift \(\mathbf{u} = \dot{\mathbf{c}}\). The beads stay in equilibrium with the moving bowl, and every run has the same weight." %}

The right bowl moves as fast as the left one, yet its beads never leave equilibrium. This idea is known in physics as *escorted* simulation (<span id="cite-vaikuntanathan2008"></span>[Vaikuntanathan and Jarzynski, 2008](#ref-vaikuntanathan2008)). For the bowl, the right push was obvious. For a general sequence of densities $$\pi_t = \hat{\pi}_t/Z_t$$, we do not know it, but we can learn it. Controlled Monte Carlo Diffusions (<span id="cite-vargas2024"></span>[Vargas et al., 2024](#ref-vargas2024)) adds a control $$\mathbf{u}_\theta$$ to the forward process,

$$d\mathbf{x} = \bigl[\nabla\ln\pi_t + \mathbf{u}_\theta\bigr]dt + \sqrt{2}\,d\mathbf{w}$$

and removes the same push in the reversed process, i.e., while the forward process moves by $$\mathbf{u}_\theta\,\Delta t$$ in a small step, the reversed one moves by $$-\mathbf{u}_\theta\,\Delta t$$. In the notation of the forward-backward ratio, $$\mathbf{a} = \nabla\ln\pi_t+\mathbf{u}_\theta$$, $$\mathbf{b} = -\nabla\ln\pi_t+\mathbf{u}_\theta$$, and $$\sigma^2 = 2$$. By Nelson's relation, the two processes agree exactly when the density of the forward process is $$\rho_t = \pi_t$$, i.e., when the samples no longer lag behind. We therefore train $$\mathbf{u}_\theta$$ so that $$\mathcal{P}_F = \mathcal{P}_R$$.

A learned push may not be perfect, so we still need the weight of a path to correct the samples. How does the push change this weight? Recall that one step of AIS shifts the target at a fixed position and then relaxes. We now move the particle by $$\mathbf{u}\,\Delta t$$ during the shift. As in a normalizing flow, the weight compares the new density at the new position, multiplied by the change in volume, with the old density at the old position:

$$\ln\frac{\hat{\pi}_{t+\Delta t}(\mathbf{x}+\mathbf{u}\,\Delta t)\,\bigl(1+\nabla\cdot\mathbf{u}\,\Delta t\bigr)}{\hat{\pi}_t(\mathbf{x})} \approx \bigl[\partial_t\ln\hat{\pi}_t + \mathbf{u}\cdot\nabla\ln\pi_t + \nabla\cdot\mathbf{u}\bigr]\Delta t$$

The relaxation leaves $$\pi_{t+\Delta t}$$ invariant, so it does not contribute, as before. Summing over the steps, the weight along a path becomes

$$\ln w = \int_0^T \bigl[\note{indigo}{\partial_t\ln\hat{\pi}_t}{work} + \note{gray}{\mathbf{u}\cdot\nabla\ln\pi_t + \nabla\cdot\mathbf{u}}{correction for the push}\bigr]dt$$

The first term is $$-\beta$$ times the work, consistent with $$w = e^{-\beta W}$$, and the other two are the correction for being pushed. For our bowl with $$\beta=1$$ and $$\mathbf{u}=\dot{\mathbf{c}}$$, the first term is $$\dot{\mathbf{c}}\cdot(\mathbf{x}-\mathbf{c})$$, the second is $$-\dot{\mathbf{c}}\cdot(\mathbf{x}-\mathbf{c})$$, and the third is zero. Hence, $$\ln w = 0$$ for every path, although the work itself still varies from path to path.

Does the same happen for a general sequence of densities? The drift $$\nabla\ln\pi_t$$ and the noise together leave $$\pi_t$$ unchanged, so $$\mathbf{u}$$ alone has to carry the density from one time to the next. This is the case when it satisfies the continuity equation $$\partial_t\pi_t = -\nabla\cdot(\pi_t\mathbf{u})$$. Dividing both sides by $$\pi_t$$ gives $$\partial_t\ln\hat{\pi}_t - \partial_t\ln Z_t = -\mathbf{u}\cdot\nabla\ln\pi_t - \nabla\cdot\mathbf{u}$$, so the integrand equals $$\partial_t\ln Z_t$$. The weight is then the same for every path, and a single run gives $$Z_T/Z_0$$. If $$\mathbf{u}$$ is imperfect, $$w$$ still has the right average, so errors in learning cost variance and not bias (up to the time discretization).

### Objectives for matching path distributions

We usually do not know a push that satisfies the continuity equation, so we need to learn it. What loss should we train with? All of the common choices act on the log ratio $$\ln(\mathcal{P}_F/\mathcal{P}_R)$$, which we know up to the constant $$\ln Z$$:

- **Its mean** is the KL divergence. The unknown constant does not affect the gradient, but the average must be taken over paths from the current forward process.
- **Its variance** is zero exactly when the ratio is constant, which means the two processes agree. The constant drops out, and the paths may come from any process that covers the relevant ones, including a replay buffer.
- **Its square**, with the constant replaced by a learned scalar $$Z_\theta$$, is the trajectory balance loss of GFlowNets.

The second option is useful when the relevant paths are rare. Our group used it for [transition path sampling](https://openreview.net/forum?id=WQV9kB1qSU) (<span id="cite-seong2025"></span>[Seong et al., 2025](#ref-seong2025)). There the target is itself a distribution over paths: molecular dynamics started in one state and conditioned on ending in another. Such paths are too rare to wait for, so we learn a bias force that produces them. Because the loss works with paths from any source, we can reuse the few good ones.

None of this requires the states to be continuous. GFlowNets (<span id="cite-bengio2021"></span>[Bengio et al., 2021](#ref-bengio2021)) carry the idea to discrete objects such as molecular graphs. A forward policy $$P_F$$ builds an object step by step, a backward policy $$P_B$$ takes it apart, and the target is a reward $$R(\mathbf{x})$$ in place of $$\hat{p}_K$$. Trajectory balance (<span id="cite-malkin2022"></span>[Malkin et al., 2022](#ref-malkin2022)) is

$$\left(\ln\frac{\noteup{teal}{Z_\theta\prod_k P_F(\mathbf{x}_{k+1}\mid\mathbf{x}_k)}{forward}}{\note{amber}{R(\mathbf{x}_K)\prod_k P_B(\mathbf{x}_k\mid\mathbf{x}_{k+1})}{backward}}\right)^2$$

Inside the logarithm is the path ratio once more. The reverse process starts from an object drawn in proportion to its reward and takes it apart. When the loss is zero for all paths, the forward policy has the same path measure, so it builds objects in proportion to their reward.

## Conclusion

We started with a bead in a moving bowl and asked which way a film of it is playing. The answer is the excess work, which is the log likelihood ratio between a process and its reverse. Replacing the bowl by any path of distributions gives annealed importance sampling, where the same quantity is the weight of a run. Its average is Jarzynski's equality, and the average of its logarithm is the gap in the second law and in the ELBO.

In physics, the two processes are given, and we read the work off their ratio. In generative modeling, we can ask the converse question. How should we choose or train the two processes so that their ratio becomes one, i.e., so that the two can no longer be told apart? For diffusion models with a fixed forward process, this leads to score matching. For GFlowNets, matching the two probabilities of each discrete trajectory gives the trajectory balance condition.

## References

- <span id="ref-neal2001"></span>R. M. Neal, "Annealed importance sampling," *Statistics and Computing*, 2001. [DOI](https://doi.org/10.1023/A:1008923215028). <a href="#cite-neal2001" class="reversefootnote" role="doc-backlink">↩</a>
- <span id="ref-jarzynski1997"></span>C. Jarzynski, "Nonequilibrium equality for free energy differences," *Physical Review Letters*, 1997. [DOI](https://doi.org/10.1103/PhysRevLett.78.2690). <a href="#cite-jarzynski1997" class="reversefootnote" role="doc-backlink">↩</a>
- <span id="ref-crooks1999"></span>G. E. Crooks, "Entropy production fluctuation theorem and the nonequilibrium work relation for free energy differences," *Physical Review E*, 1999. [DOI](https://doi.org/10.1103/PhysRevE.60.2721). <a href="#cite-crooks1999" class="reversefootnote" role="doc-backlink">↩</a>
- <span id="ref-zwanzig1954"></span>R. W. Zwanzig, "High-temperature equation of state by a perturbation method," *Journal of Chemical Physics*, 1954. [DOI](https://doi.org/10.1063/1.1740409). <a href="#cite-zwanzig1954" class="reversefootnote" role="doc-backlink">↩</a>
- <span id="ref-shirts2003"></span>M. R. Shirts, E. Bair, G. Hooker, and V. S. Pande, "Equilibrium free energies from nonequilibrium measurements using maximum-likelihood methods," *Physical Review Letters*, 2003. [DOI](https://doi.org/10.1103/PhysRevLett.91.140601). <a href="#cite-shirts2003" class="reversefootnote" role="doc-backlink">↩</a>
- <span id="ref-anderson1982"></span>B. D. O. Anderson, "Reverse-time diffusion equation models," *Stochastic Processes and their Applications*, 1982. [DOI](https://doi.org/10.1016/0304-4149(82)90051-5). <a href="#cite-anderson1982" class="reversefootnote" role="doc-backlink">↩</a>
- <span id="ref-songml2021"></span>Y. Song, C. Durkan, I. Murray, and S. Ermon, "Maximum likelihood training of score-based diffusion models," *NeurIPS*, 2021. [arXiv](https://arxiv.org/abs/2101.09258). <a href="#cite-songml2021" class="reversefootnote" role="doc-backlink">↩</a>
- <span id="ref-ho2020"></span>J. Ho, A. Jain, and P. Abbeel, "Denoising diffusion probabilistic models," *NeurIPS*, 2020. [arXiv](https://arxiv.org/abs/2006.11239). <a href="#cite-ho2020" class="reversefootnote" role="doc-backlink">↩</a>
- <span id="ref-vaikuntanathan2008"></span>S. Vaikuntanathan and C. Jarzynski, "Escorted free energy simulations: Improving convergence by reducing dissipation," *Physical Review Letters*, 2008. [DOI](https://doi.org/10.1103/PhysRevLett.100.190601). <a href="#cite-vaikuntanathan2008" class="reversefootnote" role="doc-backlink">↩</a>
- <span id="ref-vargas2024"></span>F. Vargas, S. Padhy, D. Blessing, and N. Nüsken, "Transport meets variational inference: Controlled Monte Carlo Diffusions," *ICLR*, 2024. [ICLR 2024](https://openreview.net/forum?id=PP1rudnxiW). <a href="#cite-vargas2024" class="reversefootnote" role="doc-backlink">↩</a>
- <span id="ref-seong2025"></span>K. Seong, S. Park, S. Kim, W. Y. Kim, and S. Ahn, "Transition path sampling with improved off-policy training of diffusion path samplers," *ICLR*, 2025. [OpenReview](https://openreview.net/forum?id=WQV9kB1qSU). <a href="#cite-seong2025" class="reversefootnote" role="doc-backlink">↩</a>
- <span id="ref-bengio2021"></span>E. Bengio, M. Jain, M. Korablyov, D. Precup, and Y. Bengio, "Flow network based generative models for non-iterative diverse candidate generation," *NeurIPS*, 2021. [NeurIPS](https://proceedings.neurips.cc/paper/2021/hash/e614f646836aaed9f89ce58e837e2310-Abstract.html). <a href="#cite-bengio2021" class="reversefootnote" role="doc-backlink">↩</a>
- <span id="ref-malkin2022"></span>N. Malkin, M. Jain, E. Bengio, C. Sun, and Y. Bengio, "Trajectory balance: Improved credit assignment in GFlowNets," *NeurIPS*, 2022. [NeurIPS](https://proceedings.neurips.cc/paper_files/paper/2022/hash/27b51baca8377a0cf109f6ecc15a0f70-Abstract-Conference.html). <a href="#cite-malkin2022" class="reversefootnote" role="doc-backlink">↩</a>
- <span id="ref-nelson1967"></span>E. Nelson, *Dynamical Theories of Brownian Motion*, Princeton University Press, 1967. [PDF](https://web.math.princeton.edu/~nelson/books/bmotion.pdf). <a href="#cite-nelson1967" class="reversefootnote" role="doc-backlink">↩</a>
