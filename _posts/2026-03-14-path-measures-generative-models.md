---
layout: post
title: "From Jarzynski's Equality to Diffusion Models"
date: 2026-03-14
last_updated: 2026-12-31
description: "How path measures connect Jarzynski's equality, free-energy estimation, annealed importance sampling, diffusion models, and GFlowNets."
post_type: technical-note
selected: true
authors: ["Sungsoo Ahn"]
order: 1
series: stochastic-generative-models
series_title: "Stochastic Processes and Generative Models"
series_description: "A reading path from stochastic dynamics to statistical mechanics, path measures, and generative modeling."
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

Consider the following two simulations. In the first simulation, we move a bowl containing a number of particles to the right. In the second simulation, we move the bowl to the left and play the resulting trajectory backward. Hence, in both animations below, the bowl moves to the right. Can you tell which one corresponds to the first simulation?

{% include animation.liquid path="assets/img/blog/pm_which_way.webp" still="assets/img/blog/pm_which_way-still.webp" alt="Two looping films side by side. In both, a translucent bowl holding small beads slides to the right. In film A the beads trail behind on the left wall. In film B they sit ahead on the right wall." caption="Film A and film B. Each bead moves randomly and independently of the others. One of the films is played backward." %}

One way to formulate this problem is to consider binary classification. Given a trajectory, we would like to infer which of the two processes generated it. Assuming that we select either process with equal probability, the optimal classifier only needs the following log likelihood ratio.

$$\ln \frac{\mathcal{P}_F[\text{path}]}{\mathcal{P}_R[\text{path}]}$$

Interestingly, the same calculation appears in several seemingly unrelated problems. In the 1990s, researchers in non-equilibrium statistical mechanics used this ratio to relate the work done on a system to the free energy difference between two equilibrium states. In annealed importance sampling (AIS), we use the corresponding importance weight to estimate a ratio of normalization constants. In diffusion models, we learn a generative process by minimizing a discrepancy between two distributions over trajectories.

In this post, I will first explain the relation between the above classification problem and the problem of estimating free energy differences. We will then derive Jarzynski's equality, the second law of thermodynamics, and Crooks' theorem using the same calculation. Finally, I will discuss how this calculation is related to diffusion models, learned samplers, and GFlowNets.

## Building Intuition: Which Way Is the Film Playing?

Film B corresponds to the second simulation. Notice that in film A, the particles tend to be on the left of the center of the bowl. This is quite natural since it takes some time for the particles to follow the movement of the bowl. For the same reason, when we move the bowl to the left, the particles tend to be on the right. Reversing the order of the frames preserves this spatial relationship.

To make this observation precise, let us model the bowl as a quadratic potential whose center $$\mathbf{c}(t)$$ moves at constant speed by a distance $$L$$ over a time interval of length $$T$$. We simulate each particle according to the following stochastic differential equation.

> **Bead in a moving bowl.** With $$U(\mathbf{x},t) = \frac{1}{2}\lVert\mathbf{x}-\mathbf{c}(t)\rVert^2$$ and inverse temperature $$\beta$$,
>
> $$d\mathbf{x} = -\nabla U(\mathbf{x},t)\,dt + \sqrt{2/\beta}\;d\mathbf{w}$$
>
> The bead starts in equilibrium, $$\mathbf{x}(0) \sim p_0 \propto e^{-\beta U(\cdot,0)}$$. The figures use $$\beta = 1$$ and $$L = 3$$.
{: .block-example }

### From films to distributions

We described the lag of the particles by comparing their positions with the center of the bowl. Since the particles move randomly, we should compare distributions rather than individual positions. There are two distributions over the position of a particle at a given time.

- **The bowl sets a target.** If the bowl stopped at time $$t$$ and we waited, the beads would settle into $$p_t \propto e^{-\beta U(\cdot,t)}$$. Moving the bowl therefore moves a distribution, from $$p_0$$ to $$p_T$$.
- **The beads have their own distribution.** Freeze the film at time $$t$$. With many beads, the picture shows a density $$\rho_t$$. It chases the target but does not have to match it.

{% include animation.liquid path="assets/img/blog/pm_film_distributions.webp" still="assets/img/blog/pm_film_distributions-still.webp" alt="Films A and B with density curves below each. In film A the filled bead density starts on top of the dashed bowl density and falls behind it. In film B it starts ahead of the dashed curve and meets it at the end." caption="Each frame of a film is a distribution. The dashed curve \(p_t\) is where the beads would settle in the current bowl. The filled curve \(\rho_t\) is the exact density of the beads, and the dots are the beads in the picture. Film A starts at equilibrium and falls behind. Film B starts ahead and ends at equilibrium." %}

Where do the two films differ? They have the same instantaneous equilibrium distribution at each time when viewed in the order shown above. However, we initialize each simulation at equilibrium. Hence, the initial frame of film A and the *final* frame of film B correspond to equilibrium samples.

A single frame does not tell us how the particles moved, so it is not enough for our classification problem. We need to distinguish three levels of information in a film:

| In the film | In mathematics |
|---|---|
| One bead, all frames | a path $$\mathbf{x}(t)$$ |
| All beads, one frame | a density $$\rho_t$$ |
| All beads, all frames | a path distribution $$\mathcal{P}$$ |

We use $$\mathcal{P}_F$$ and $$\mathcal{P}_R$$ to denote the distributions over trajectories in films A and B, respectively. By marginalizing a trajectory distribution at a given time, we obtain the distribution of the corresponding frame. The converse does not hold in general since the marginals do not specify the dependence between consecutive frames.

This is also how to read a diffusion model. Each frame of the noising film is a noisier version of the data distribution, from $$p_{\text{data}}$$ in the first frame to nearly Gaussian noise in the last.

### Effect of the speed of the protocol

How far $$\rho_t$$ falls behind depends on how fast the bowl moves. Here are both path distributions at two speeds:

{% include figure.liquid loading="eager" path="assets/img/blog/pm_path_ensembles.svg" alt="Position against time for many bead paths. With a fast bowl, the mean forward path falls below the dashed bowl center and the mean reversed path rises above it. With a slow bowl, all three curves nearly coincide." class="img-fluid rounded" zoomable=true caption="Forward paths (teal) and reversed films (amber), with their exact means as thick lines. When the bowl moves fast, the means separate on either side of the bowl center. When it moves slowly, the two ensembles are almost the same." %}

If the bowl moves slowly, the beads stay close to equilibrium at every moment, and equilibrium has no arrow of time. If it moves fast, the beads are always catching up.

### Wasted work

How can we quantify the extent to which a particle lags behind the center? Suppose we move the bowl by a small amount while fixing the position of the particle. If the particle is to the left of the center and we move the bowl to the right, its potential energy increases. Summing these changes in the potential energy along a trajectory gives the **work** $$W$$ done on the particle.

For example, if we additionally increase the potential by a constant $$h$$, the work increases by $$h$$ for every trajectory, regardless of how slowly we move the bowl. This part of the work tells us nothing about how far the particles lag behind, so we would like to subtract it.

What should we subtract in general? Suppose that we move the bowl infinitely slowly, so that the particles stay in equilibrium throughout. The work we spend in this case is the *free energy difference* $$\Delta F$$, which depends only on the first and the last potentials. We will define it precisely in the next section. As we will see, no protocol can spend less than $$\Delta F$$ on average, and any excess comes from moving too fast. We will therefore refer to $$W - \Delta F$$ as the **wasted work**. In our example, translating the bowl changes neither its shape nor its height, so $$\Delta F = 0$$.

The following figure shows the accumulated wasted work along each trajectory.

{% include animation.liquid path="assets/img/blog/pm_wasted_work.webp" still="assets/img/blog/pm_wasted_work-still.webp" alt="Films A and B with a running plot of wasted work below each. In film A the beads trail behind the bowl and the average wasted work climbs to about plus 3.3. In film B the beads run ahead and it sinks to about minus 3.7." caption="Wasted work read off each film as it plays. Thin lines are the 36 beads shown above, and the thick line is their average. In film A, the bowl keeps lifting beads that trail behind, so the meter climbs. In film B, the beads run ahead and the bowl moves in under them, so the meter sinks. A few beads mislead us: their lines end on the wrong side of zero." %}

Note that the sign of the work changes when we reverse a trajectory together with the protocol. This explains the negative average in film B. Even in film A, we occasionally observe a trajectory with negative wasted work due to the randomness in the dynamics.

How is this quantity related to the classification problem in the introduction? As we will derive below, the log likelihood ratio is precisely the wasted work in units of $$1/\beta$$.

$$\ln \frac{\mathcal{P}_F}{\mathcal{P}_R} = \beta\,(W - \Delta F)$$

A large positive value means the film is almost certainly playing forward, a large negative value means backward, and zero means we cannot tell. If each film is equally likely to be the forward one, Bayes' rule turns the reading into a probability:

$$\Pr(\text{forward} \mid \text{path}) = \frac{1}{1 + e^{-\beta(W-\Delta F)}}$$

This is logistic regression with wasted work as the only feature.

How confident is this classifier at different speeds? For our bead, we can compute the average work exactly for $$\beta = 1$$. The bowl moves at speed $$L/T$$, and a particle slides back toward the center at a rate equal to its distance from the center. The mean lag $$\ell(t)$$ therefore follows $$\ell' = L/T - \ell$$ with $$\ell(0) = 0$$, i.e., $$\ell(t) = \frac{L}{T}(1 - e^{-t})$$. When the bowl moves by a small distance, the energy of a particle increases by this distance times its lag. Multiplying the mean lag by the speed and integrating over time gives

$$\langle W \rangle = \frac{L^2}{T^2}\bigl(T - 1 + e^{-T}\bigr)$$

The lag builds up over about one unit of time, so $$T=1$$ is fast and $$T=20$$ is slow. The fast bowl ($$T=1$$) costs $$3.31$$ on average, and a path with that much work is forward with probability $$0.96$$. The slow bowl ($$T=20$$) costs only $$0.43$$, and we are close to guessing.

## The Free Energy Problem

In the previous example, we could immediately conclude that $$\Delta F$$ was zero since translating the potential does not change its normalization constant. For a general molecular system, computing this difference is itself an important problem.

### Comparing two states

What does $$\Delta F$$ measure when the potential changes its shape as well? Let $$\mathbf{x}$$ be the positions of all atoms in a system, and $$U(\mathbf{x})$$ its potential energy. In equilibrium, the positions follow the Boltzmann distribution

$$p(\mathbf{x}) = \frac{e^{-\beta U(\mathbf{x})}}{Z}, \qquad Z = \int e^{-\beta U(\mathbf{x})}\,d\mathbf{x}$$

From an ML perspective, this is an energy-based model with an intractable normalization constant $$Z$$. Each thermodynamic state specifies a distribution over molecular configurations. Its **free energy** is defined as $$F = -\beta^{-1}\ln Z$$. The value of $$F$$ for a single state is not very informative, since adding a constant to $$U$$ shifts it by the same constant. We are therefore interested in the difference between the free energies of two states.

> **Free energy difference.** For two states A and B,
>
> $$\Delta F = F_B - F_A = -\frac{1}{\beta}\ln\frac{Z_B}{Z_A}$$
{: .block-definition }

If $$\Delta F$$ is negative, B is the more stable state. For a drug, A and B can be the molecule in water and the molecule bound to its target, so the surroundings and hence the potential energy differ. For a protein, they can be the unfolded and the folded shapes. In this case, both states share the same potential energy, and a state is a region of configurations. We can still use the above definition by integrating only over the region, as if the energy were infinite outside it. For a crystal, they can be two ways to pack the same molecule. The computational problem is always the same: find the ratio of two normalizers when neither of them can be computed.

### Why one jump is not enough

Although we cannot compute the two integrals, we can write their ratio as an average over samples from A alone (<span id="cite-zwanzig1954"></span>[Zwanzig, 1954](#ref-zwanzig1954)):

$$\frac{Z_B}{Z_A} = \left\langle e^{-\beta\,(U_B(\mathbf{x}) - U_A(\mathbf{x}))}\right\rangle_A$$

This is the standard importance sampling identity, called *free energy perturbation* in statistical mechanics. The issue is the variance of the estimator when the two distributions have little overlap. To illustrate this, let A and B be the equilibrium distributions corresponding to the initial and final positions of the bowl, respectively.

{% include figure.liquid loading="lazy" path="assets/img/blog/pm_bridge.svg" alt="Left: a teal bell curve at 0 and a purple bell curve at L with little overlap. Dots below the axis are samples from the teal curve, and only four of sixty, in rose, reach the purple one. Right: the same two curves with five thin curves between them, each overlapping strongly with the next." class="img-fluid rounded" zoomable=true caption="(a) Where the bead settles in the first bowl (\(p_0\), teal) and in the last one (\(p_K\), purple). Dots are 60 samples from \(p_0\), and the rose ones lie where \(p_K\) is larger. (b) The same two distributions with five positions of the bowl in between. Each curve overlaps strongly with the next one." %}

In panel (a), the region where the density of B is larger than that of A contains only 7% of the samples from A but accounts for 93% of the expectation. Even in this one-dimensional example, the estimate depends heavily on a small fraction of the samples. This issue can be significantly worse for high-dimensional molecular systems.

A natural idea is to introduce a sequence of intermediate distributions such that two consecutive distributions have sufficient overlap, as illustrated in panel (b). In our example, this amounts to gradually moving the center of the bowl from its initial position to its final position.

However, as we saw in film A, the distribution of the samples at the final time generally differs from $$p_K$$. Can we still use these samples to estimate the ratio of normalization constants? The idea of AIS is to apply importance sampling to the entire trajectory.

## The Path Ratio

To apply importance sampling to the entire trajectory, we need the ratio of the two trajectory distributions. We derive it in discrete time, where the joint density of a trajectory $$\mathbf{x}_0, \ldots, \mathbf{x}_K$$ factorizes into the initial density and the transition densities. The result holds for any sequence of distributions, not only for bowls.

### The setup

Take a sequence of unnormalized densities $$\hat{p}_0, \ldots, \hat{p}_K$$ that leads from A to B, with normalizers $$Z_k$$, so that $$p_k = \hat{p}_k / Z_k$$. For the beads, $$\hat{p}_k = e^{-\beta U_k}$$, where $$U_k$$ is the bowl at step $$k$$. Draw $$\mathbf{x}_0 \sim p_0$$ and repeat two moves:

1. **Shift.** Replace $$\hat{p}_k$$ by $$\hat{p}_{k+1}$$ while the state stays at $$\mathbf{x}_k$$.
2. **Relax.** Draw $$\mathbf{x}_{k+1} \sim T_{k+1}(\cdot \mid \mathbf{x}_k)$$, where the kernel $$T_{k+1}$$ leaves $$p_{k+1}$$ invariant.

{% include figure.liquid loading="eager" path="assets/img/blog/pm_shift_relax.svg" alt="Three panels. A bead rests near the bottom of a parabola. The parabola shifts right and the bead is lifted vertically. The bead then slides down the new parabola along a wavy line." class="img-fluid rounded" zoomable=true caption="One step of the process. The shift moves the bowl under a fixed bead and changes its energy by the work \(U_{k+1}(\mathbf{x}_k) - U_k(\mathbf{x}_k)\). The relaxation moves the bead in a fixed bowl and exchanges heat with the surroundings." %}

This is the algorithm of AIS (<span id="cite-neal2001"></span>[Neal, 2001](#ref-neal2001)). It is also a time discretization of the bead, provided that the relaxation step keeps $$p_{k+1}$$ exactly invariant, for example through a Metropolis correction. Each relaxation may be short. Nothing requires the state to reach equilibrium.

We also need the counterpart of the second simulation, where the bowl moves back. This reversed process undoes the moves in the opposite order. It draws $$\mathbf{x}_K \sim p_K$$, relaxes, shifts back, and repeats. Its kernel $$\tilde{T}_{k}$$ is the time reversal of $$T_k$$ at equilibrium:

$$p_k(\mathbf{x})\,T_k(\mathbf{y}\mid\mathbf{x}) = p_k(\mathbf{y})\,\tilde{T}_k(\mathbf{x}\mid\mathbf{y})$$

In words, if the bowl stays fixed, a movie of a system in equilibrium looks the same forward under $$T_k$$ and backward under $$\tilde{T}_k$$. When $$T_k$$ satisfies detailed balance, the two kernels are equal.

### Computing the likelihood ratio

The two path probabilities are

$$\begin{aligned}
\mathcal{P}_F &= p_0(\mathbf{x}_0)\prod_{k=0}^{K-1} T_{k+1}(\mathbf{x}_{k+1}\mid\mathbf{x}_k)\\
\mathcal{P}_R &= p_K(\mathbf{x}_K)\prod_{k=0}^{K-1} \tilde{T}_{k+1}(\mathbf{x}_{k}\mid\mathbf{x}_{k+1})
\end{aligned}$$

Computing this ratio directly would require the transition densities, which we may not know. Fortunately, the reversal identity turns every ratio of kernels into a ratio of densities, so the kernels cancel:

$$\frac{\mathcal{P}_F}{\mathcal{P}_R} = \frac{p_0(\mathbf{x}_0)}{p_K(\mathbf{x}_K)}\prod_{k=0}^{K-1}\frac{p_{k+1}(\mathbf{x}_{k+1})}{p_{k+1}(\mathbf{x}_k)}$$

Now collect the terms at each state. The state $$\mathbf{x}_k$$ appears once in a numerator, under the density it relaxed in, and once in a denominator, under the next density. The final state cancels completely, which leaves

$$\frac{\mathcal{P}_F}{\mathcal{P}_R} = \prod_{k=0}^{K-1}\frac{p_{k}(\mathbf{x}_k)}{p_{k+1}(\mathbf{x}_k)}$$

Note that we are left with the ratios corresponding to the changes in the target distribution at fixed particle positions. In particular, if we keep the bowl fixed and simulate the dynamics at equilibrium, we cannot distinguish the two processes. Separating the normalization constants, we obtain

> **Path ratio.** Let $$w = \prod_{k=0}^{K-1} \hat{p}_{k+1}(\mathbf{x}_k)/\hat{p}_k(\mathbf{x}_k)$$. Then
>
> $$\frac{\mathcal{P}_R}{\mathcal{P}_F} = \frac{w}{Z_K/Z_0}$$
{: .block-lemma }

This is what we needed for estimating the ratio of normalization constants. The weight $$w$$ can be computed along the path, and the unknown normalizers enter only as one constant.

### In the language of physics

It remains to connect this ratio to the wasted work of the bead. For $$\hat{p}_k = e^{-\beta U_k}$$, the logarithm of $$w$$ is $$-\beta$$ times a sum of energy changes at fixed state. This sum is the work we introduced for the bead:

$$W = \sum_{k=0}^{K-1}\bigl[U_{k+1}(\mathbf{x}_k) - U_k(\mathbf{x}_k)\bigr], \qquad w = e^{-\beta W}$$

The ratio of normalizers is the free energy difference, $$Z_K/Z_0 = e^{-\beta\Delta F}$$. Inserting both, the path ratio becomes $$\ln(\mathcal{P}_F/\mathcal{P}_R) = \beta(W-\Delta F)$$, as promised.

In physics, the wasted work $$W - \Delta F$$ is called the **dissipated work**. The path ratio says that dissipation and evidence for the direction of time are the same thing.

## Three Consequences

What can we learn about a physical system from this ratio? Write $$r = \mathcal{P}_F/\mathcal{P}_R$$ for the path ratio, so that $$\ln r = \beta(W-\Delta F)$$, and $$\langle\cdot\rangle_F$$ for an average over forward paths. Three laws of physics are three things we can do with $$r$$:

| Do this | Use this fact | Get this |
|---|---|---|
| Average $$1/r$$ | $$\mathcal{P}_R$$ sums to one | Jarzynski: $$\langle e^{-\beta W}\rangle_F = e^{-\beta\Delta F}$$ |
| Average $$\ln r$$ | a KL is never negative | Second law: $$\langle W\rangle_F \ge \Delta F$$ |
| Group paths by $$W$$ | $$r$$ depends only on $$W$$ | Crooks: $$\frac{P_F(W)}{P_R(-W)} = e^{\beta(W-\Delta F)}$$ |

### Average the ratio: Jarzynski's equality

We first return to the question of whether samples that lag behind can still give us the free energy difference. Averaging $$\mathcal{P}_R/\mathcal{P}_F$$ over forward paths gives the total probability of $$\mathcal{P}_R$$, which is one. Therefore the average weight is the ratio of normalizers:

> **AIS and Jarzynski's equality.**
>
> $$\langle w \rangle_F = \frac{Z_K}{Z_0} \quad\Longleftrightarrow\quad \langle e^{-\beta W}\rangle_F = e^{-\beta \Delta F}$$
{: .block-lemma }

The equality on the right is due to <span id="cite-jarzynski1997"></span>[Jarzynski (1997)](#ref-jarzynski1997). What I find interesting about this result is that we can estimate an equilibrium quantity using trajectories that can be arbitrarily far from equilibrium. In the discrete setting above, we need an exact sample from $$p_0$$, transition kernels that leave the corresponding distributions invariant, and support of the forward path distribution covering that of the reversed process.

The weights also repair the lag. The last frame of film A shows $$\rho_T$$, not the target $$p_T$$. However, reweighting $$\mathcal{P}_F$$ by $$w$$ and normalizing gives $$\mathcal{P}_R$$, and film B does end at the target. Hence, for any function $$f$$ of the final position,

$$\frac{\langle w\,f(\mathbf{x}_K)\rangle_F}{\langle w\rangle_F} = \langle f\rangle_{p_K}$$

In other words, if each bead counts in proportion to its weight, the last frame represents $$p_T$$. This is exact for the averages over all possible paths. With a finite number of beads, we only obtain an estimate, which becomes accurate as we add more beads.

### Average the logarithm: the second law and the ELBO

Jarzynski's equality averages the exponential of the work. What about the average work itself, i.e., what a protocol costs us? Averaging $$\ln(\mathcal{P}_F/\mathcal{P}_R)$$ gives a KL divergence, which cannot be negative:

$$\beta\bigl(\langle W\rangle_F - \Delta F\bigr) = \mathrm{KL}(\mathcal{P}_F\,\Vert\,\mathcal{P}_R) \ge 0$$

This is the second law of thermodynamics, $$\langle W\rangle_F \ge \Delta F$$, with an exact expression for the gap. It confirms the claim we made when defining the wasted work, i.e., on average we cannot spend less than the infinitely slow protocol does. In the notation of AIS, the same line reads

$$\ln\frac{Z_K}{Z_0} - \langle \ln w\rangle_F = \mathrm{KL}(\mathcal{P}_F\,\Vert\,\mathcal{P}_R)$$

Here, $$\langle\ln w\rangle_F$$ is an evidence lower bound (ELBO). The gap is exactly the KL divergence between the two path distributions, i.e., the expected log likelihood ratio in our classification problem. For example, the gaps for the fast and slow protocols are 3.31 and 0.43 nats, respectively.

### Sort paths by work: Crooks' theorem

Both results above are about averages. Can we say something about the entire distribution of the work, which is what we observe when we repeat an experiment many times? Since the ratio depends on the path only through $$W$$, we can group all paths with the same work.

Here, we need to be careful about the sign of the work in the reversed process. Let $$P_F(W)$$ be the distribution of the work in the first simulation, and let $$P_R(W)$$ be the distribution of the work we spend in the second simulation, when we actually move the bowl to the left. Film B plays this simulation backward, which flips the sign of the work. Hence, a film B with work $$W$$ comes from a simulation with work $$-W$$, and the readings of film B are distributed as $$P_R(-W)$$. Grouping the paths then gives (<span id="cite-crooks1999"></span>[Crooks, 1999](#ref-crooks1999))

> **Crooks' fluctuation theorem.**
>
> $$\frac{P_F(W)}{P_R(-W)} = e^{\beta(W-\Delta F)}$$
{: .block-lemma }

The two distributions cross exactly at $$W = \Delta F$$, where the film gives no hint about its direction.

{% include figure.liquid loading="eager" path="assets/img/blog/pm_work_distributions.svg" alt="Two panels of bell-shaped work distributions, forward in teal and reversed in amber. For the fast bowl they are wide and far apart. For the slow bowl they are narrow and mostly overlap. In both panels they cross at the free-energy difference." class="img-fluid rounded" zoomable=true caption="Work distributions for the bead. Histograms are simulations and curves are the exact Gaussians. The two always cross at \(\Delta F\). Moving slowly brings them together." %}

### Why unbiased does not mean easy

Jarzynski's equality is exact, but the average can be dominated by runs we almost never see. Which runs are these? Crooks' theorem gives the answer. Multiplying $$P_F(W)$$ by the normalized weight $$e^{-\beta(W-\Delta F)}$$ gives $$P_R(-W)$$, the amber curve. The runs that carry the average are the forward runs that look like typical reversed films. For the fast bowl, the amber curve is centered at $$W = -3.31$$, and only about one forward run in 200 has work this low.

The extreme case is $$K=1$$, a single shift with no relaxation. This is the one jump from before, where the samples rarely land where they are needed. Intermediate distributions help because each shift is small and the relaxations in between let the state follow. But the overlap problem has not disappeared. It has moved from configurations to paths: now the forward paths must overlap with the reversed ones.

There are three ways to do better. We can move slowly, which costs time. We can record both films and find where the work distributions cross. The best way to do so amounts to the logistic regression from earlier, with $$\Delta F$$ as the unknown bias (<span id="cite-shirts2003"></span>[Shirts et al., 2003](#ref-shirts2003)). Or we can change the dynamics so that the films agree, which is where learning comes in.

## Diffusion Models: Learning the Reversed Film

How does this discussion relate to diffusion models? So far, we specified both the forward and reverse processes. In a diffusion model, we typically specify the forward process and learn the reverse process. The forward process gradually perturbs a data point with noise,

$$d\mathbf{x} = \mathbf{f}(\mathbf{x},t)\,dt + g(t)\,d\mathbf{w}, \qquad \mathbf{x}(0)\sim p_0 = p_{\text{data}}$$

and we *learn* a second process that starts from noise and runs from $$t=T$$ to $$t=0$$. The goal is that its film, played backward, cannot be told from the noising film.

Note that there is no separate target that the noised samples lag behind. From now on, $$p_t$$ denotes the density of the noised samples themselves, i.e., the role played by $$\rho_t$$ for the beads.

### Two reverse processes to compare

To measure how far we are from this goal, we would like to compute the KL divergence between the two films. This is easier if we describe both of them as processes running from noise to data. Fortunately, the noising film can itself be generated backward. Starting from $$\mathbf{x}(T)\sim p_T$$, we follow the reverse-time SDE, which for a small step $$\Delta t$$ and $$\mathbf{z}\sim\mathcal{N}(\mathbf{0},I)$$ is approximately

$$\mathbf{x}_{t-\Delta t} = \mathbf{x}_t - \bigl[\mathbf{f} - g^2\nabla\ln p_t(\mathbf{x}_t)\bigr]\Delta t + g\sqrt{\Delta t}\,\mathbf{z}$$

The [Fokker-Planck post](/blog/2026/fokker-planck-equation/) showed that this process has the right density at every time. A stronger statement holds: in the limit of small steps, it has the same distribution over whole paths as the noising process, $$\mathcal{P}_F$$ (<span id="cite-anderson1982"></span>[Anderson, 1982](#ref-anderson1982)).

The model $$\mathcal{P}_\theta$$ makes two replacements. It starts from a simple prior $$\pi$$ instead of $$p_T$$, and it uses a network $$\mathbf{s}_\theta(\mathbf{x},t)$$ instead of the score $$\nabla\ln p_t$$. Everything else is the same.

### The path KL is score matching

How much does replacing the score by a network change the path distribution? For small steps, both processes take Gaussian steps with the same variance $$g^2\Delta t$$, and their means differ by $$g^2(\nabla\ln p_t - \mathbf{s}_\theta)\,\Delta t$$. The KL divergence between two such Gaussians is the squared distance of the means divided by twice the variance:

$$\frac{\lVert g^2(\nabla\ln p_t - \mathbf{s}_\theta)\,\Delta t\rVert^2}{2g^2\Delta t} = \frac{g^2}{2}\,\lVert\nabla\ln p_t-\mathbf{s}_\theta\rVert^2\,\Delta t$$

The KL divergence between two Markov chains is the sum of these per-step divergences, averaged over the paths of the first process. One power of $$\Delta t$$ survives, so the sum becomes an integral. The starting points add one more term.

> **Path KL of a diffusion model.**
>
> $$\begin{aligned}
> \mathrm{KL}(\mathcal{P}_F\,\Vert\,\mathcal{P}_\theta) ={}& \mathrm{KL}(p_T\,\Vert\,\pi)\\
> &+ \int_0^T \frac{g^2}{2}\,\mathbb{E}_{p_t}\lVert\nabla\ln p_t-\mathbf{s}_\theta\rVert^2\,dt
> \end{aligned}$$
{: .block-lemma }

The integral is a score matching loss. In continuous time, this comparison of two drifts is known as Girsanov's theorem, and it needs the usual regularity conditions. In the end, however, we care about the generated samples and not about the paths that led to them. The path KL controls this as well. Looking at only the last frame of the film cannot make two processes easier to tell apart, so

$$\mathrm{KL}(p_{\text{data}}\,\Vert\,p_\theta) \le \mathrm{KL}(\mathcal{P}_F\,\Vert\,\mathcal{P}_\theta)$$

This is how a regression on scores becomes a bound on the likelihood (<span id="cite-songml2021"></span>[Song et al., 2021](#ref-songml2021)).

{% include animation.liquid path="assets/img/blog/pm_diffusion_films.webp" still="assets/img/blog/pm_diffusion_films-still.webp" alt="Three looping panels in which a cloud of Gaussian noise gathers into a two-armed spiral. The first two panels end in the same sharp spiral. The third ends in a blurred, thick spiral." caption="Left: a noising film played backward. Middle: samples generated from noise with the exact score. Right: samples generated with the score of a blurred spiral, as if the network could not resolve the arms. The first two films have the same path distribution up to the small mismatch at the noisy end. The third does not, and the path KL measures by how much. It is about 0.7 nats, which corresponds to odds of about two to one per path. A single path is weak evidence, although the whole cloud is clearly different." %}

Two remarks connect this to practice. The true score is unknown, but denoising score matching replaces it with the score of $$p(\mathbf{x}_t\mid\mathbf{x}_0)$$. At each time, this changes the loss only by a constant that does not depend on the model. Since this constant can grow without bound as $$t\to 0$$, we typically start the integral at a small positive time. Also, the bound requires the weight $$g^2/2$$. The simplified loss of DDPM (<span id="cite-ho2020"></span>[Ho et al., 2020](#ref-ho2020)) uses a different weight over time. It has the same ideal solution, but it is no longer this KL.

### Importance weights and the ELBO

Diffusion models are often introduced through an ELBO instead of a path KL. How is it related to the ELBO we derived from the second law? Fix a data point $$\mathbf{x}_0$$ and define the weight

$$w = \frac{\mathcal{P}_\theta(\mathbf{x}_0,\ldots,\mathbf{x}_K)}{\mathcal{P}_F(\mathbf{x}_1,\ldots,\mathbf{x}_K\mid\mathbf{x}_0)}$$

Its average over noising paths is the model likelihood $$p_\theta(\mathbf{x}_0)$$, just as the average of $$e^{-\beta W}$$ was a ratio of normalizers. The average of $$\ln w$$ is a lower bound on $$\ln p_\theta(\mathbf{x}_0)$$, just as the average work was a bound on $$\Delta F$$. Noising plays the part of the moving bowl, and the learned process plays the part of the bowl moved back. The gap in the bound was the dissipated work. Here it is the KL divergence between two distributions over the noisy states given the same $$\mathbf{x}_0$$, i.e., $$\mathcal{P}_F(\cdot\mid\mathbf{x}_0)$$ and $$\mathcal{P}_\theta(\cdot\mid\mathbf{x}_0)$$. This is not yet the path KL in the box above, which also compares the distributions of $$\mathbf{x}_0$$. We obtain it by averaging the gap over the data and adding $$\mathrm{KL}(p_{\text{data}}\,\Vert\,p_\theta)$$.

Note that the interpretation of $$-\ln w$$ as physical work was specific to the thermodynamic setting. The derivation of the bound only required the two distributions over trajectories.

## Learning Both Films: Samplers and GFlowNets

Suppose now that we have no data, only an unnormalized density $$\hat{p}_K$$ to sample from. This is the setting of AIS, and of molecular simulation. We can again learn, but this time we may also change the forward process.

### Carrying the beads

The beads lag because only the noise and the slope of the bowl move them. What if we also push each bead with the velocity of the bowl?

{% include animation.liquid path="assets/img/blog/pm_escorted.webp" still="assets/img/blog/pm_escorted-still.webp" alt="Two looping films of a bowl sliding right. On the left, the beads trail behind the bottom of the bowl. On the right, the beads stay centered in the bowl as it moves." caption="The same bowl and the same speed, without and with a push. On the right, every bead receives the extra drift \(\mathbf{u} = \dot{\mathbf{c}}\). The beads stay in equilibrium with the moving bowl, every run has the same weight, and the film has no visible direction relative to the bowl." %}

The right film moves as fast as the left one, yet it dissipates nothing. This idea is known in physics as *escorted* simulation (<span id="cite-vaikuntanathan2008"></span>[Vaikuntanathan and Jarzynski, 2008](#ref-vaikuntanathan2008)). For the bowl, the right push was obvious. For a general sequence of densities $$\pi_t = \hat{\pi}_t/Z_t$$, we do not know it, but we can learn it. Controlled Monte Carlo Diffusions (<span id="cite-vargas2024"></span>[Vargas et al., 2024](#ref-vargas2024)) adds a control $$\mathbf{u}_\theta$$ to the forward process,

$$d\mathbf{x} = \bigl[\nabla\ln\pi_t + \mathbf{u}_\theta\bigr]dt + \sqrt{2}\,d\mathbf{w}$$

and removes the same push in the reversed process, i.e., while the forward process moves by $$\mathbf{u}_\theta\,\Delta t$$ in a small step, the reversed one moves by $$-\mathbf{u}_\theta\,\Delta t$$. We then train $$\mathbf{u}_\theta$$ so that $$\mathcal{P}_F = \mathcal{P}_R$$.

How does the push change the weight of a path? Recall that one step of AIS shifts the target at a fixed position and then relaxes. We now move the particle by $$\mathbf{u}\,\Delta t$$ during the shift. As in a normalizing flow, the weight compares the new density at the new position, multiplied by the change in volume, with the old density at the old position:

$$\ln\frac{\hat{\pi}_{t+\Delta t}(\mathbf{x}+\mathbf{u}\,\Delta t)\,\bigl(1+\nabla\cdot\mathbf{u}\,\Delta t\bigr)}{\hat{\pi}_t(\mathbf{x})} \approx \bigl[\partial_t\ln\hat{\pi}_t + \mathbf{u}\cdot\nabla\ln\pi_t + \nabla\cdot\mathbf{u}\bigr]\Delta t$$

The relaxation leaves $$\pi_{t+\Delta t}$$ invariant, so it does not contribute, as before. Summing over the steps, the weight along a path becomes

$$\ln w = \int_0^T \bigl[\partial_t\ln\hat{\pi}_t + \mathbf{u}\cdot\nabla\ln\pi_t + \nabla\cdot\mathbf{u}\bigr]dt$$

The first term is $$-\beta$$ times the work, consistent with $$w = e^{-\beta W}$$, and the other two are the correction for being pushed. For our bowl with $$\beta=1$$ and $$\mathbf{u}=\dot{\mathbf{c}}$$, the first term is $$\dot{\mathbf{c}}\cdot(\mathbf{x}-\mathbf{c})$$, the second is $$-\dot{\mathbf{c}}\cdot(\mathbf{x}-\mathbf{c})$$, and the third is zero. Hence, $$\ln w = 0$$ for every path, although the work itself still varies from path to path.

Does the same happen for a general sequence of densities? The drift $$\nabla\ln\pi_t$$ and the noise together leave $$\pi_t$$ unchanged, so $$\mathbf{u}$$ alone has to carry the density from one time to the next. This is the case when it satisfies the continuity equation $$\partial_t\pi_t = -\nabla\cdot(\pi_t\mathbf{u})$$. Dividing both sides by $$\pi_t$$ gives $$\partial_t\ln\hat{\pi}_t - \partial_t\ln Z_t = -\mathbf{u}\cdot\nabla\ln\pi_t - \nabla\cdot\mathbf{u}$$, so the integrand equals $$\partial_t\ln Z_t$$. The weight is then the same for every path, and a single run gives $$Z_T/Z_0$$. If $$\mathbf{u}$$ is imperfect, $$w$$ still has the right average, so errors in learning cost variance and not bias (up to the time discretization).

### Objectives for matching path distributions

We usually do not know a push that satisfies the continuity equation, so we need to learn it. What loss should we train with? All of the common choices act on the log ratio $$\ln(\mathcal{P}_F/\mathcal{P}_R)$$, which we know up to the constant $$\ln Z$$:

- **Its mean** is the KL divergence. The unknown constant does not affect the gradient, but the average must be taken over paths from the current forward process.
- **Its variance** is zero exactly when the ratio is constant, which means the two processes agree. The constant drops out, and the paths may come from any process that covers the relevant ones, including a replay buffer.
- **Its square**, with the constant replaced by a learned scalar $$Z_\theta$$, is the trajectory balance loss of GFlowNets.

The second option is useful when the relevant paths are rare. Our group used it for [transition path sampling](https://openreview.net/forum?id=WQV9kB1qSU) (<span id="cite-seong2025"></span>[Seong et al., 2025](#ref-seong2025)). There the target is itself a distribution over paths: molecular dynamics started in one state and conditioned on ending in another. Such paths are too rare to wait for, so we learn a bias force that produces them. Because the loss works with paths from any source, we can reuse the few good ones.

None of this requires the states to be continuous. GFlowNets (<span id="cite-bengio2021"></span>[Bengio et al., 2021](#ref-bengio2021)) carry the idea to discrete objects such as molecular graphs. A forward policy $$P_F$$ builds an object step by step, a backward policy $$P_B$$ takes it apart, and the target is a reward $$R(\mathbf{x})$$ in place of $$\hat{p}_K$$. Trajectory balance (<span id="cite-malkin2022"></span>[Malkin et al., 2022](#ref-malkin2022)) is

$$\left(\ln\frac{Z_\theta\prod_k P_F(\mathbf{x}_{k+1}\mid\mathbf{x}_k)}{R(\mathbf{x}_K)\prod_k P_B(\mathbf{x}_k\mid\mathbf{x}_{k+1})}\right)^2$$

Inside the logarithm is the path ratio once more. The reversed film starts from an object drawn in proportion to its reward and takes it apart. When the loss is zero for all paths, the forward policy is that film played backward, so it builds objects in proportion to their reward.

## Conclusion

We started with a binary classification problem of determining the direction of a trajectory. For a system driven out of equilibrium, the log likelihood ratio of the two path distributions is proportional to the dissipated work. By considering its exponential, its expectation, and its distribution, we obtained Jarzynski's equality, the second law, and Crooks' theorem, respectively.

In generative modeling, we can ask the converse question. How should we parameterize and train one or both processes so that it becomes difficult to distinguish their trajectories? For diffusion models with a fixed forward process, the path-space KL divergence leads to a score matching objective. For GFlowNets, matching the two probabilities of each discrete trajectory gives the trajectory balance condition.

## Appendix: The Ratio in Continuous Time

The main text used discrete steps and kernels that leave a known distribution invariant. A learned process has no such distribution, so we need a formula that uses only the two drifts. Here we derive it for two general diffusions with the same noise $$\sigma$$ by taking the limit of small steps. The forward process has drift $$\mathbf{a}$$ and starts from $$\mu$$. The reversed process starts from $$\nu$$ at time $$T$$ and steps backward with drift $$\mathbf{b}$$:

$$\begin{aligned}
\mathbf{x}_{t+\Delta t} &= \mathbf{x}_t + \mathbf{a}_t(\mathbf{x}_t)\,\Delta t + \sigma\sqrt{\Delta t}\,\mathbf{z}\\
\mathbf{x}_{t} &= \mathbf{x}_{t+\Delta t} - \mathbf{b}_{t+\Delta t}(\mathbf{x}_{t+\Delta t})\,\Delta t + \sigma\sqrt{\Delta t}\,\mathbf{z}'
\end{aligned}$$

Write $$\Delta\mathbf{x} = \mathbf{x}_{t+\Delta t}-\mathbf{x}_t$$. The log ratio of the two Gaussian kernels is

$$\frac{\lVert\Delta\mathbf{x}-\mathbf{b}\,\Delta t\rVert^2 - \lVert\Delta\mathbf{x}-\mathbf{a}\,\Delta t\rVert^2}{2\sigma^2\Delta t}$$

The large terms $$\lVert\Delta\mathbf{x}\rVert^2/\Delta t$$ cancel. Summing the rest gives the formula used by [Vargas et al. (2024)](#ref-vargas2024):

> **Forward-backward ratio.**
>
> $$\begin{aligned}
> \ln\frac{d\mathcal{P}_F}{d\mathcal{P}_R} ={}& \ln\frac{\mu(\mathbf{x}_0)}{\nu(\mathbf{x}_T)}\\
> &+ \frac{1}{\sigma^2}\int_0^T\Bigl(\mathbf{a}\cdot\overrightarrow{d\mathbf{x}} - \tfrac{1}{2}\lVert\mathbf{a}\rVert^2dt\Bigr)\\
> &- \frac{1}{\sigma^2}\int_0^T\Bigl(\mathbf{b}\cdot\overleftarrow{d\mathbf{x}} - \tfrac{1}{2}\lVert\mathbf{b}\rVert^2dt\Bigr)
> \end{aligned}$$
{: .block-lemma }

The arrows matter. The first integral evaluates $$\mathbf{a}$$ at the left end of each step (an [Itô integral](/blog/2026/ito-calculus/#ito-integral)), and the second evaluates $$\mathbf{b}$$ at the right end.

**Recovering work.** Let us check that this agrees with the discrete result. For the bead, $$\sigma^2 = 2/\beta$$ and $$\mathbf{a} = -\nabla U$$. The reversed bead also slides downhill, but backward in time, so $$\mathbf{b} = +\nabla U$$. The squared terms cancel. The two integrals average the left-end and right-end rules, which is the Stratonovich integral $$\circ$$:

$$-\frac{\beta}{2}\int_0^T\nabla U\cdot\bigl(\overrightarrow{d\mathbf{x}}+\overleftarrow{d\mathbf{x}}\bigr) = -\beta\int_0^T\nabla U\circ d\mathbf{x}$$

Stratonovich integrals obey the ordinary chain rule, $$dU = \partial_tU\,dt + \nabla U\circ d\mathbf{x}$$. With $$W = \int_0^T\partial_tU\,dt$$ and $$\Delta U = U_T(\mathbf{x}_T)-U_0(\mathbf{x}_0)$$, the integral equals $$-\beta(\Delta U - W)$$. The equilibrium endpoints contribute $$\beta(\Delta U-\Delta F)$$. Adding the two gives

$$\ln\frac{d\mathcal{P}_F}{d\mathcal{P}_R} = \beta(W-\Delta F)$$

The integral $$\int\nabla U\circ d\mathbf{x}$$ is the heat absorbed by the bead, so the chain rule here is the first law of thermodynamics.

**When the films agree.** In the main text, the goal of learning was to make the two films indistinguishable. Which drift achieves this? The ratio is one on every path exactly when $$\nu$$ is the final density of the forward process and

$$\mathbf{b}_t = \mathbf{a}_t - \sigma^2\nabla\ln\rho_t$$

where $$\rho_t$$ is the density of the forward process at time $$t$$ (<span id="cite-nelson1967"></span>[Nelson, 1967](#ref-nelson1967)). With $$\mathbf{a}=\mathbf{f}$$ and $$\sigma = g$$, this is the reverse-time SDE of a diffusion model. For the controlled sampler, $$\mathbf{a} = \nabla\ln\pi_t+\mathbf{u}$$ and $$\sigma^2=2$$. Asking for $$\rho_t=\pi_t$$ gives the matching reversed drift $$\mathbf{b} = -\nabla\ln\pi_t+\mathbf{u}$$.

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
