---
layout: post
title: "Understanding the Adjoint Schrödinger Bridge Sampler"
date: 2026-08-30
last_updated: 2026-12-31
description: "How ASBS combines Schrödinger bridges, stochastic control, adjoint matching, and a learned endpoint corrector for energy-based sampling."
post_type: technical-note
authors: ["Sungsoo Ahn"]
categories: [generative-modeling]
tags: [incomplete, energy-based-models, schrodinger-bridges, stochastic-control, diffusion-samplers]
draft: true
sitemap: false
noindex: true
toc:
  sidebar: left
related_posts: false
---

<p style="color: #666; font-size: 0.9em; margin-bottom: 1.5em;">
<em>This post explains the NeurIPS 2025 Adjoint Schrödinger Bridge Sampler from its path-space objective to its practical matching losses. The intended reader knows diffusion models and need not know stochastic control or Schrödinger bridges. If you have not seen SDEs before, the post on <a href="/blog/2026/ito-calculus/">Itô calculus</a> introduces them, and the post on <a href="/blog/2026/linearly-solvable-stochastic-control/">linearly solvable control</a> treats the control problem in more detail. Claims about convergence and scalability remain tied to their proof assumptions.</em>
</p>

## Introduction

Suppose that we are given the energy function of a molecule and would like to generate its configurations with the correct probabilities. If we had samples of these configurations, we could train a diffusion model. Instead, we can only evaluate the energy and its gradient. Can we still train a diffusion process that starts from an easy distribution, such as a Gaussian, and ends at the distribution defined by the energy?

A natural idea is to push the samples toward low energy. However, this is not enough. Even without any push, the noise of the process already carries the samples to some places more often than to others, and how often depends on where each sample started. To end at the correct distribution, we need to account for this.

The Adjoint Schrödinger Bridge Sampler (ASBS) learns a second network, called the *corrector*, for this purpose. The two networks are trained in turns, each with a simple regression loss. In this post, I will explain where the two losses come from and why alternating them leads to the desired distribution. The derivation uses ideas from several fields, i.e., Schrödinger bridges, stochastic control, and score matching. I will introduce each of them when we need it, starting from the discrete case.

## The information problem in energy-based diffusion sampling

Let us first be precise about what we know and what we do not know. The energy tells us how probable one state is relative to another. It does not tell us where the probable states are, so a sampler has to find them and send the right fraction of samples to each region.

> **Energy-defined sampling problem.** Let $$E\colon\mathbb R^d\to\mathbb R$$ be differentiable and suppose
>
> $$
> 0<Z=\int_{\mathbb R^d}e^{-E(x)}dx<\infty.
> $$
>
> The target probability density is
>
> $$
> \nu(x)=\frac{e^{-E(x)}}{Z}.
> $$
>
> ASBS assumes access to samples from a source law $$\mu$$, evaluations of $$E$$ and $$\nabla E$$, and tractable simulation and transition scores for a reference diffusion. It does not assume access to samples from $$\nu$$ or to $$Z$$. The objective is to learn a controlled path law with initial marginal $$\mu$$ and terminal marginal $$\nu$$.
{: .block-definition }

### Discrete counterpart with unnormalized state weights

How much does the energy tell us without the constant $$Z$$? On a finite state space, assign each state the weight

$$
\widetilde\nu_i=e^{-E_i}.
$$

The normalized target is

$$
\nu_i
=
\frac{\widetilde\nu_i}{\sum_j\widetilde\nu_j}.
$$

We can compute every probability ratio, since $$\nu_i/\nu_j=e^{-(E_i-E_j)}$$ does not contain the denominator. With a large number of states, however, computing the denominator or finding the states with large weights requires visiting all of them. In a continuous space, the counterpart of the ratio between neighboring states is the gradient, $$\nabla\log\nu=-\nabla E$$, which does not contain $$Z$$ either.

### Continuous formulation and available information

A diffusion model is trained with samples from the target, which we do not have. What can we use instead? We have samples from a source distribution $$\mu$$, such as a Gaussian. For molecules, a common choice is a *harmonic prior*, i.e., a Gaussian in which bonded atoms are tied together by springs, so that a sample already has a roughly connected geometry. We can evaluate $$\nabla E$$ at any point. We can also simulate a process we have designed ourselves, and we know its transition probabilities if we choose it to be simple. Finally, we can run the current sampler and look at where its samples start and end. Every training target in this post is built from these four ingredients.

The method of <span id="cite-liu2025"></span>[Liu et al., 2025](#ref-liu2025) uses them in two coupled regressions. *Adjoint Matching* learns the push, which we will call the *control*. *Corrector Matching* learns the correction for the noise mentioned in the introduction. To derive them, we first need to decide which process we would like to learn.

## Schrödinger bridge as the closest path law with two endpoints

There are many processes that start from $$\mu$$ and end at $$\nu$$. To obtain a well-defined problem, we need to choose one of them. A Schrödinger bridge chooses the one closest to a simple reference process, e.g., pure noise. The closeness is measured by the KL divergence between the two distributions over paths, which is introduced in the post on [path measures](/blog/2026/path-measures/).

> **ASBS Schrödinger bridge problem.** Let $$R$$ be the path law of
>
> $$
> dX_t=f_t(X_t)dt+\sigma_t dW_t,
> \qquad X_0\sim\mu,
> $$
>
> on $$t\in[0,1]$$. The Schrödinger bridge from $$\mu$$ to $$\nu$$ is
>
> $$
> P^*=\arg\min_P
> \left\{
> D_{\mathrm{KL}}(P\|R)
> \ \middle|\ P_0=\mu,\ P_1=\nu
> \right\}.
> $$
>
> If an admissible control generates
>
> $$
> dX_t=[f_t(X_t)+\note{indigo}{\sigma_tu_t(X_t)}{control}]dt+\note{teal}{\sigma_t dW_t}{noise},
> $$
>
> the KL divergence is
>
> $$
> D_{\mathrm{KL}}(P^u\|R)
> =\frac12\mathbb E_{P^u}\!\left[
> \int_0^1\lVert u_t(X_t)\rVert^2dt
> \right].
> $$
>
> Thus the bridge uses the smallest control, on average, that satisfies both endpoint constraints.
{: .block-definition }

### Discrete counterpart with endpoint-constrained path KL

What does the solution look like? For a finite Markov chain with reference path law $$R(x_{0:N})$$, the discrete bridge is

$$
P^*
=
\arg\min_{P:\,P_0=\mu,\,P_N=\nu}
D_{\mathrm{KL}}(P\|R).
$$

The constraints only involve the first and the last states. We therefore split the KL divergence into a part for the pair of endpoints and a part for the states in between:

$$
D_{\mathrm{KL}}(P\|R)
=D_{\mathrm{KL}}(P_{0,N}\|R_{0,N})
+\mathbb E_{P_{0,N}}\!\left[
D_{\mathrm{KL}}\bigl(P(\cdot\mid X_0,X_N)\,\|\,R(\cdot\mid X_0,X_N)\bigr)
\right].
$$

We can make the second term zero without affecting the constraints by copying the reference, i.e., given the endpoint pair $$(i,j)$$, the optimal process moves between them exactly as the reference does.

It remains to choose the endpoint matrix. The constraints fix its row sums and column sums. Hence, we introduce a multiplier $$\alpha_i$$ for each row and $$\beta_j$$ for each column. Setting the derivative with respect to $$P_{0,N}(i,j)$$ to zero gives $$\log\frac{P_{0,N}(i,j)}{R_{0,N}(i,j)}+1=\alpha_i+\beta_j$$. Exponentiating both sides, we obtain

$$
P_{0,N}^*(i,j)=a_iR_{0,N}(i,j)b_j,
$$

where $$a_i$$ and $$b_j$$ are positive. In other words, we rescale the rows of the reference to obtain the source marginal and the columns to obtain the target marginal. The continuous bridge has the same form, with functions of $$x_0$$ and $$x_1$$ in place of $$a_i$$ and $$b_j$$.

### Control convention and Girsanov cost

Before we use this form in continuous time, we should fix how the control enters the process, since ASBS places the noise scale $$\sigma_t$$ in front of it. The reference SDE is

$$
dX_t=f_t(X_t)dt+\sigma_t dW_t,
\qquad X_0\sim\mu,
$$

and the controlled SDE is

$$
dX_t
=
\bigl[f_t(X_t)+\sigma_tu_t(X_t)\bigr]dt
+\sigma_t dW_t,
\qquad X_0\sim\mu,
$$

for $$t\in[0,1]$$. Here, $$\sigma_t$$ is a positive number, and $$R$$ and $$P^u$$ denote the distributions over paths of the two processes. With this choice, there are three similar quantities that are easy to confuse.

- $$u_t$$ is the control, measured in units of the noise. This is the output of the network.
- $$\sigma_tu_t$$ is the actual correction to the SDE drift.
- $$\nabla\log\varphi_t$$, which we will introduce below, is a gradient. We will see that $$u_t=\sigma_t\nabla\log\varphi_t$$, so the drift correction is $$\sigma_t^2\nabla\log\varphi_t$$.

How much does a control cost in terms of the KL divergence? Over a short time $$\Delta t$$, both processes take a Gaussian step with variance $$\sigma_t^2\,\Delta t$$, and their means differ by $$\sigma_tu_t\,\Delta t$$. The KL divergence between the two steps is the squared distance divided by twice the variance, i.e., $$\frac12\lVert u_t\rVert^2\Delta t$$. This explains the choice of units, since $$\sigma_t$$ cancels. Adding up the steps gives the following formula, known as *Girsanov's theorem*.

$$
D_{\mathrm{KL}}(P^u\|R)
=
\mathbb E_{P^u}\!\left[
\frac12\int_0^1\lVert u_t(X_t)\rVert^2dt
\right].
$$

Hence, finding the Schrödinger bridge amounts to finding the smallest control that carries $$\mu$$ to $$\nu$$.

### Two Schrödinger potentials

In the discrete case, the solution was determined by the row and column factors $$a_i$$ and $$b_j$$. To find the control, we need their continuous counterparts. We also need to know what they look like at intermediate times, since the control acts at every time. The following functions provide this. At the endpoints, $$\varphi_1$$ corresponds to $$b_j$$, and $$\hat\varphi_0$$ to $$a_i$$ times the source probability.

> **Schrödinger potentials.** For a Markov reference with transition density $$r_{t\mid s}(x\mid y)$$, the positive bridge potentials satisfy
>
> $$
> \varphi_t(x)
> =\int r_{1\mid t}(y\mid x)\varphi_1(y)dy,
> $$
>
> $$
> \hat\varphi_t(x)
> =\int r_{t\mid0}(x\mid y)\hat\varphi_0(y)dy.
> $$
>
> Their boundary products impose the endpoint constraints.
>
> $$
> \varphi_0\hat\varphi_0=\mu,
> \qquad
> \varphi_1\hat\varphi_1=\nu.
> $$
>
> The bridge endpoint density and the optimal forward control are
>
> $$
> p_{0,1}^*(x_0,x_1)
> =\note{purple}{\hat\varphi_0(x_0)}{source potential}\,
> \note{gray}{r_{1\mid0}(x_1\mid x_0)}{reference}\,
> \note{purple}{\varphi_1(x_1)}{terminal potential},
> $$
>
> $$
> u_t^*(x)=\sigma_t\nabla\log\varphi_t(x).
> $$
>
> The actual state-space drift correction is $$\sigma_t^2\nabla\log\varphi_t$$. The factors are unique up to reciprocal positive scaling.
{: .block-definition }

Do these conditions give the correct endpoints? Integrating over $$x_1$$ replaces the last two factors by $$\varphi_0(x_0)$$ and gives $$p_0^*=\hat\varphi_0\varphi_0=\mu$$. Integrating over $$x_0$$ replaces the first two factors by $$\hat\varphi_1(x_1)$$ and gives $$p_1^*=\hat\varphi_1\varphi_1=\nu$$. For an intermediate time $$t$$, the same calculation gives the density of the bridge as the product of the two potentials.

$$
p_t^*(x)=\varphi_t(x)\hat\varphi_t(x).
$$

What does this tell us about the control? By definition, $$\varphi_t(x)$$ is the average of $$\varphi_1(X_1)$$ over the reference paths that leave $$x$$ at time $$t$$. In other words, it measures how promising the position $$x$$ is. Recall that the bridge reweights the reference by $$\varphi_1$$ at the end. A short reference step from $$x$$ to $$x'$$ is therefore reweighted by how promising $$x'$$ is compared to $$x$$,

$$
\frac{\varphi_{t+\Delta t}(x')}{\varphi_t(x)}
\approx
\exp\!\left(\nabla\log\varphi_t(x)^\top(x'-x)\right).
$$

The reference step is a Gaussian with variance $$\sigma_t^2\,\Delta t$$. Multiplying it by the exponential of a linear function shifts its mean by the variance times the slope, i.e., by $$\sigma_t^2\nabla\log\varphi_t(x)\,\Delta t$$. Comparing this with the drift correction $$\sigma_tu_t$$, we obtain

$$
u_t^*(x)=\sigma_t\nabla\log\varphi_t(x).
$$

Reweighting a process by a positive function in this way is called a *Doob transform*. Classifier guidance in diffusion models has the same form, with $$\varphi_t$$ in the role of the classifier.

The other potential, $$\hat\varphi_t$$, does not appear in the control. However, the two are tied together by the constraint $$\varphi_1\hat\varphi_1=\nu$$, so we will need it to find $$\varphi_1$$. Established Schrödinger-bridge theory gives this factorization and preservation of reference conditional bridges (<span id="cite-leonard2014"></span>[Léonard, 2014](#ref-leonard2014)).

To train the control, we will also need to know how the bridge moves between its endpoints. Conditional on $$(X_0,X_1)=(x_0,x_1)$$, the endpoint factors are constants and cancel during normalization. The intermediate path therefore follows the reference conditional bridge. Hence, ASBS only changes the probability of each endpoint pair, and reuses the reference's stochastic interpolation between each pair.

### Derivation of the terminal-cost control problem

If we knew $$\varphi_1$$, we could compute the control. We do not, and the constraint that the process has to end at $$\nu$$ is difficult to impose on a neural network. Can we replace the constraint by a cost on the final position? The boundary condition $$\varphi_1\hat\varphi_1=\nu$$ tells us which cost to choose.

> **Endpoint corrector and corrected terminal cost.** The terminal boundary equation $$\varphi_1\hat\varphi_1=\nu$$ implies
>
> $$
> g(x)=-\log\varphi_1(x)
> =\log\frac{\hat\varphi_1(x)}{\nu(x)}
> =\note{amber}{E(x)}{energy}+\note{purple}{\log\hat\varphi_1(x)}{correction}+\note{gray}{\log Z}{constant}.
> $$
>
> Therefore
>
> $$
> \nabla g(x)=\note{amber}{\nabla E(x)}{energy gradient}+\note{purple}{\nabla\log\hat\varphi_1(x)}{endpoint corrector}.
> $$
>
> The bridge control solves the unconstrained terminal-cost problem
>
> $$
> \inf_u\mathbb E_{P^u}\!\left[
> \note{indigo}{\frac12\int_0^1\lVert u_t(X_t)\rVert^2dt}{control cost}
> +\note{amber}{\log\frac{\hat\varphi_1(X_1)}{\nu(X_1)}}{terminal cost}
> \right].
> $$
>
> ASBS calls $$\nabla\log\hat\varphi_1$$ the endpoint corrector. The unknown constant $$\log Z$$ has no effect on the gradient or optimal control.
{: .block-definition }

Why does this cost lead to the bridge? Consider paths from a fixed starting point $$x_0$$, and let $$P$$ be the distribution over the controlled paths. Since the first term is the KL divergence from the reference, the objective is $$D_{\mathrm{KL}}(P\|R)+\mathbb E_P[g(X_1)]$$. Let $$Q^g$$ be the reference reweighted by $$e^{-g(X_1)}$$ and normalized by $$Z_g(x_0)=\mathbb E_R[e^{-g(X_1)}\mid X_0=x_0]$$. Expanding the logarithm in the KL divergence gives

$$
D_{\mathrm{KL}}(P\|R)+\mathbb E_P[g(X_1)]
=
D_{\mathrm{KL}}(P\|Q^g)-\log Z_g(x_0).
$$

The last term does not depend on $$P$$, so the minimum is $$P=Q^g$$. In other words, a control with a terminal cost $$g$$ reweights the reference by $$e^{-g}$$. The bridge reweights it by $$\varphi_1$$, so we need $$g=-\log\varphi_1$$. Using the boundary condition and $$\nu(x)=e^{-E(x)}/Z$$, we obtain

$$
g(x)
=
\log\frac{\hat\varphi_1(x)}{\nu(x)}
=
E(x)+\log\hat\varphi_1(x)+\log Z.
$$

The unknown $$\log Z$$ is additive. It does not affect $$\nabla g$$ or the optimal control, so ASBS never needs to estimate it.

Note that we normalized the paths from each starting point separately. Does the mixture over all starting points still end at $$\nu$$? Since $$g=-\log\varphi_1$$,

$$
e^{-g(x_1)}
=\frac{\nu(x_1)}{\hat\varphi_1(x_1)}
=\varphi_1(x_1).
$$

For a fixed source point $$x_0$$, the normalizer is

$$
\int r_{1\mid0}(x_1\mid x_0)e^{-g(x_1)}dx_1
=\int r_{1\mid0}(x_1\mid x_0)\varphi_1(x_1)dx_1
=\varphi_0(x_0).
$$

Starting from $$X_0\sim\mu$$, the resulting endpoint density is therefore

$$
\begin{aligned}
p_{0,1}^g(x_0,x_1)
&=\mu(x_0)
r_{1\mid0}(x_1\mid x_0)
\frac{\varphi_1(x_1)}{\varphi_0(x_0)}\\
&=\hat\varphi_0(x_0)
r_{1\mid0}(x_1\mid x_0)
\varphi_1(x_1),
\end{aligned}
$$

where the second line uses $$\mu=\hat\varphi_0\varphi_0$$. This is exactly the bridge endpoint joint law. A final integration verifies the desired target.

$$
\begin{aligned}
p_1^g(x_1)
&=\varphi_1(x_1)
\int r_{1\mid0}(x_1\mid x_0)\hat\varphi_0(x_0)dx_0\\
&=\varphi_1(x_1)\hat\varphi_1(x_1)
=\nu(x_1).
\end{aligned}
$$

This is Theorem 3.1 of the paper. The constraint on the final distribution is gone, and what we do not know is concentrated in the corrector $$\nabla\log\hat\varphi_1$$.

What does the corrector do? The control follows the negative gradient of the terminal cost, $$-\nabla g=\nabla\log\nu-\nabla\log\hat\varphi_1$$. This is the score of the target minus a score that describes where the source and the noise already carry the samples. For example, suppose that every sample starts at zero, the reference is a Brownian motion with $$\sigma_t=1$$, and the target is $$\mathcal N(0,1)$$. The reference already ends at the target, so no control is needed. With the energy alone, however, we would reweight $$\mathcal N(0,1)$$ by $$e^{-x^2/2}$$ and end at $$\mathcal N(0,\frac12)$$, which is too narrow. In this case, $$\nabla\log\hat\varphi_1(x)=-x$$ cancels $$\nabla E(x)=x$$, and the control vanishes as it should.

## Endpoint correction beyond the energy gradient

In the example above, all samples started from the same point, and the corrector was simply the score of the final distribution of the reference. Would the same correction work for a general source? If so, we could estimate it once and would not need to learn it. The following calculation shows that it does not work in general, since the reference remembers where each sample started.

> **Source-dependent terminal normalization.** Let $$R^{x_0}$$ be the reference path law conditioned on $$X_0=x_0$$. A terminal cost $$g$$ defines the source-preserving tilted law
>
> $$
> P^g(d\omega\mid X_0=x_0)
> =\frac{e^{-g(X_1)}}{Z_g(x_0)}
> R(d\omega\mid X_0=x_0),
> $$
>
> where
>
> $$
> Z_g(x_0)
> =\mathbb E_R[e^{-g(X_1)}\mid X_0=x_0].
> $$
>
> Its terminal density is
>
> $$
> p_1^g(x_1)
> =e^{-g(x_1)}
> \int \mu(x_0)
> \frac{r_{1\mid0}(x_1\mid x_0)}{Z_g(x_0)}dx_0.
> $$
>
> The normalizer $$Z_g(x_0)$$ stays inside the integral, so the final distribution is not simply the reference one multiplied by $$e^{-g}$$.
{: .block-definition }

### Discrete counterpart with source-dependent normalizers

Let us see how large this effect is in the simplest case. Let $$K_{ij}=R(X_1=j\mid X_0=i)$$ be a finite-state reference transition and let $$\mu_i$$ be the source law. Its terminal marginal is $$r_j=\sum_i\mu_iK_{ij}$$. The natural weight that would turn this marginal into the target is

$$
w_j=\frac{\nu_j}{r_j}.
$$

Keeping the source state fixed requires the row-specific normalizer

$$
Z_i=\sum_jK_{ij}w_j.
$$

After tilting each row and mixing over the source, the new terminal law is

$$
p_j^w
=
w_j\sum_i\mu_i\frac{K_{ij}}{Z_i}.
$$

If every row of $$K$$ equals $$r$$, then all $$Z_i=1$$ and $$p_j^w=\nu_j$$. For a source-dependent transition matrix, the $$Z_i$$ need not agree, so they remain inside the mixture and the same global weight can miss the target.

For example, take two states with $$\mu=(0.5,0.5)$$, a reference that stays in the same state with probability $$0.9$$, and the target $$\nu=(0.8,0.2)$$. The reference ends at $$(0.5,0.5)$$, so the weights are $$w=(1.6,0.4)$$. The normalizers of the two rows are $$1.48$$ and $$0.52$$, and we end at $$(0.64,0.36)$$. This is far from the target. Since most samples stay where they started, favoring the first state by a factor of $$4$$ is not enough to move them. To reach $$\nu$$, we need a factor of about $$14$$.

### Formal continuous derivation

The same happens in continuous space. For a generic terminal cost $$g$$, reweighting the reference from each starting point gives

$$
P^*(d\omega\mid X_0=x_0)
=
\frac{e^{-g(X_1)}}{Z(x_0)}
R(d\omega\mid X_0=x_0),
$$

where

$$
Z(x_0)
=
\mathbb E_R[e^{-g(X_1)}\mid X_0=x_0].
$$

The initial marginal must remain $$\mu$$, so normalization occurs separately for each $$x_0$$. If $$Z(x_0)$$ varies with the starting state, it changes the terminal mixture after integrating over $$X_0$$.

When is this not a problem? If the final position does not depend on the initial one, every starting point has the same normalizer. The ASBS paper calls such a reference **memoryless**, i.e., its endpoint joint law factorizes.

$$
R_{0,1}(x_0,x_1)=R_0(x_0)R_1(x_1).
$$

This should not be confused with the Markov property, which only says that the future depends on the past through the present. For example, a Brownian motion is Markov, but its final position clearly depends on where it started.

For a memoryless reference, choosing

$$
g(x)=\log\frac{r_1(x)}{\nu(x)}
$$

gives $$e^{-g}=\nu/r_1$$ and

$$
Z(x_0)
=
\int r_1(x_1)\frac{\nu(x_1)}{r_1(x_1)}dx_1
=1.
$$

The tilt reaches $$\nu$$. If the endpoint conditional $$r_{1\mid0}(x_1\mid x_0)$$ depends on $$x_0$$, the same weight $$w=\nu/r_1$$ gives a different normalizer for every starting point.

$$
Z(x_0)
=\int r_{1\mid0}(x_1\mid x_0)
\frac{\nu(x_1)}{r_1(x_1)}dx_1.
$$

Mixing over $$X_0\sim\mu$$, the terminal density becomes

$$
\begin{aligned}
p_1^g(x_1)
&=\int \mu(x_0)
r_{1\mid0}(x_1\mid x_0)
\frac{w(x_1)}{Z(x_0)}dx_0\\
&=\frac{\nu(x_1)}{r_1(x_1)}
\int \mu(x_0)
\frac{r_{1\mid0}(x_1\mid x_0)}{Z(x_0)}dx_0.
\end{aligned}
$$

The factor $$1/Z(x_0)$$ cannot leave the integral, so the reference marginal $$r_1$$ no longer cancels. In general, we end at a different distribution. This is the bias we observed with two states. Note that the weight here is $$\nu/r_1$$. Using the energy alone, i.e., the weight $$e^{-E}$$, ignores the reference marginal as well.

Why not simply choose a memoryless reference? A source such as the harmonic prior is useful precisely because the final configuration can benefit from the initial geometry. Samples that start near different low-energy regions, which a molecule rarely leaves, should end there with different probabilities. A memoryless reference discards this information.

If all samples start from a single point, there is only one normalizer and the issue disappears, as in our Brownian example. Adjoint Sampling uses this case with a Brownian reference and the terminal cost $$\log(r_1/\nu)$$ (<span id="cite-havens2025"></span>[Havens et al., 2025](#ref-havens2025)). ASBS replaces $$r_1$$ by the bridge's learned $$\hat\varphi_1$$, which allows any source that we can sample from. We now explain how to train the two networks.

## Adjoint Matching for turning terminal sensitivity into feedback

Suppose for now that we know the corrector. We then know the gradient of the terminal cost at the final position $$X_1$$, but the sampler needs a control at every earlier position $$X_t$$. Computing it from $$u_t^*=\sigma_t\nabla\log\varphi_t$$ would require an average over all the futures of $$X_t$$. Adjoint Matching avoids this by turning the average into a regression.

> **Adjoint Matching population objective.** Let $$h(x)$$ approximate $$\nabla\log\hat\varphi_1(x)$$, and freeze a current sampler $$\bar u$$. Write $$P^{\bar u}$$ for the distribution over its paths, and draw
>
> $$
> t\sim\rho,
> \qquad
> (X_0,X_1)\sim P_{0,1}^{\bar u},
> \qquad
> X_t\sim R_{t\mid0,1}(\cdot\mid X_0,X_1).
> $$
>
> For the zero-base-drift ASBS reference, the regression target is built from the gradient of the terminal cost, called the *adjoint*:
>
> $$
> a_t=a_1=\nabla E(X_1)+h(X_1).
> $$
>
> The population regression is
>
> $$
> \mathcal L_{\mathrm{AM}}(v;\bar u,h)
> =\mathbb E\!\left[
> \left\lVert
> \note{indigo}{v_t(X_t)}{control}+\note{amber}{\sigma_t[\nabla E+h](X_1)}{scaled adjoint}
> \right\rVert^2
> \right].
> $$
>
> Its unique $$L^2$$ minimizer is
>
> $$
> v_t^*(x)
> =-\sigma_t\mathbb E\!\left[
> [\nabla E+h](X_1)
> \ \middle|\ t,X_t=x
> \right].
> $$
>
> At an ideal fixed point with the exact corrector, this field is the control $$u_t^*$$ of the bridge.
{: .block-definition }

### Discrete counterpart with backward sensitivity

How does a gradient at the end tell us what to do earlier? If the dynamics were deterministic, we could backpropagate. For deterministic discrete dynamics $$x_{k+1}=F_k(x_k)$$ and terminal cost $$g(x_N)$$, a perturbation obeys

$$
\delta x_{k+1}=\nabla F_k(x_k)\delta x_k.
$$

Define the terminal adjoint $$a_N=\nabla g(x_N)$$. Preserving the first-order pairing $$a_k^\top\delta x_k$$ across one step gives

$$
a_k
=
\nabla F_k(x_k)^\top a_{k+1}.
$$

This is reverse-mode differentiation, and $$a_k$$ tells us how the terminal cost changes when we move $$x_k$$. With noise, many different futures start from the same state, and each of them gives a different $$a_k$$. Since the control can only depend on the current state, we expect to average them.

### Formal adjoint dynamics and regression

Let us verify this for the reference used in ASBS, which has no drift, i.e., $$f_t=0$$. Such a reference only adds noise, so its final position is $$X_1=x+\xi$$ when it starts from $$X_t=x$$, where the noise $$\xi$$ does not depend on $$x$$. Hence, with $$\varphi_1=e^{-g}$$,

$$
\varphi_t(x)=\mathbb E_\xi\!\left[e^{-g(x+\xi)}\right].
$$

We can now differentiate inside the average. Dividing by $$\varphi_t(x)$$ gives

$$
\nabla\log\varphi_t(x)
=
-\frac{\mathbb E_\xi\!\left[e^{-g(x+\xi)}\,\nabla g(x+\xi)\right]}
{\mathbb E_\xi\!\left[e^{-g(x+\xi)}\right]}
=
-\mathbb E_{P^*}\!\left[\nabla g(X_1)\mid X_t=x\right].
$$

The last equality holds because reweighting the reference by $$e^{-g(X_1)}$$ and normalizing gives the bridge $$P^*$$. Multiplying by $$\sigma_t$$, we obtain the optimal control.

$$
u_t^*(x)
=
-\sigma_t
\mathbb E_{P^*}[\nabla g(X_1)\mid X_t=x],
\qquad
\nabla g=\nabla E+\nabla\log\hat\varphi_1.
$$

In other words, we should push against the average gradient of the terminal cost over the futures of the *optimal* process. Without drift, moving $$X_t$$ moves $$X_1$$ by the same amount, so the adjoint is constant along the path, i.e., $$a_t=\nabla g(X_1)$$. With a drift $$f_t$$, it would change as in the discrete case, $$-da_t=(\nabla f_t(X_t))^\top a_t\,dt$$.

The controlled process, which generates our samples, does have a drift, since the control is part of it. You might therefore wonder why we do not backpropagate through the control. The derivation above only differentiates the reference, where the control does not appear. For a control that is not optimal, there would be additional terms, but they are proportional to $$u_t+\sigma_ta_t$$ and average to zero at the optimum. Adjoint Matching drops them (<span id="cite-domingo2025"></span>[Domingo-Enrich et al., 2025](#ref-domingo2025)).

We can now turn the formula for the optimal control into a loss. The formula is a conditional average, and the standard way to learn a conditional average is to minimize a squared error. ASBS therefore minimizes

$$
\mathcal L_{\mathrm{AM}}(u;h)
=
\mathbb E\!\left[
\left\lVert
u_t(X_t)
+\sigma_t\bigl(\nabla E+h\bigr)(X_1)
\right\rVert^2
\right],
$$

where $$h\approx\nabla\log\hat\varphi_1$$. To see that the minimizer is the conditional average, define

$$
Y_t=-\sigma_t(\nabla E+h)(X_1).
$$

For any candidate function $$u_t$$,

$$
\begin{aligned}
\mathbb E[\lVert u_t(X_t)-Y_t\rVert^2]
&=\mathbb E\!\left[
\left\lVert
u_t(X_t)-\mathbb E[Y_t\mid X_t]
\right\rVert^2
\right]\\
&\quad+
\mathbb E\!\left[
\left\lVert
Y_t-\mathbb E[Y_t\mid X_t]
\right\rVert^2
\right].
\end{aligned}
$$

The cross term vanishes after conditioning on $$X_t$$. The second term does not depend on $$u_t$$, so the population minimizer is

$$
u_t^*(x)
=\mathbb E[Y_t\mid X_t=x]
=-\sigma_t
\mathbb E[(\nabla E+h)(X_1)\mid X_t=x].
$$

The formula for the control requires averaging over the bridge $$P^*$$, which we do not have. Which samples should we use instead? In one Adjoint Matching (AM) update, ASBS samples

$$
t\sim\rho(t),
\qquad
(X_0,X_1)\sim P_{0,1}^{\bar u},
\qquad
X_t\sim R_{t\mid0,1}(\cdot\mid X_0,X_1).
$$

Here $$\rho$$ is the chosen training-time distribution. The endpoints come from the current sampler, and the intermediate state comes from the reference, given these endpoints.

The current sampler does not move between its endpoints in this way. However, the optimal one does, since the bridge keeps the reference paths between the endpoints. Hence, at the solution, the samples have exactly the distribution required by the formula. This choice is also convenient, since we can sample the intermediate state directly. For the zero-drift Gaussian reference, define

$$
\kappa_{t\mid s}=\int_s^t\sigma_r^2dr.
$$

Conditioning the jointly Gaussian increments gives

$$
R_{t\mid0,1}(\cdot\mid x_0,x_1)
=\mathcal N\!\left(
x_0+\frac{\kappa_{t\mid0}}{\kappa_{1\mid0}}(x_1-x_0),
\frac{\kappa_{t\mid0}\kappa_{1\mid t}}{\kappa_{1\mid0}}I
\right).
$$

We can therefore store the endpoints and draw as many intermediate states as we like, without simulating the process again.

One subtlety remains. The endpoints come from the current sampler, so the distribution inside the expectation also depends on $$u$$. The notation

$$
\bar u=\operatorname{stopgrad}(u)
$$

means that we treat the samples as fixed data when we differentiate the loss. The control is updated using samples from the previous control, and we repeat this until it no longer changes. For the ideal loss, the only control that stays unchanged is the optimal one ([Domingo-Enrich et al., 2025](#ref-domingo2025)), although this does not guarantee that a neural network finds it.

## Corrector Matching for learning the missing potential

We assumed that the corrector $$\nabla\log\hat\varphi_1$$ is known. How can we learn it? By definition, $$\hat\varphi_1$$ is obtained by spreading $$\hat\varphi_0$$ with the noise of the reference. This is similar to a diffusion model, where the noisy density is obtained by spreading the data distribution, and we learn its score by denoising score matching. The only difference is that we do not have samples from $$\hat\varphi_0$$. As we will see, the endpoint pairs of the sampler are sufficient.

> **Corrector Matching population objective.** Suppose
>
> $$
> \hat\varphi_t(x)
> =\int r_{t\mid0}(x\mid x_0)\hat\varphi_0(x_0)dx_0.
> $$
>
> Under the corresponding bridge joint law,
>
> $$
> \nabla\log\hat\varphi_t(x)
> =\mathbb E\!\left[
> \nabla_x\log r_{t\mid0}(x\mid X_0)
> \ \middle|\ X_t=x
> \right].
> $$
>
> Therefore the unique $$L^2$$ minimizer of
>
> $$
> \mathbb E\!\left[
> \left\lVert
> h_t(X_t)-\nabla_{X_t}\log r_{t\mid0}(X_t\mid X_0)
> \right\rVert^2
> \right]
> $$
>
> is $$h_t^*(x)=\nabla\log\hat\varphi_t(x)$$. ASBS uses the terminal case $$t=1$$ and endpoint pairs from its current half-bridge stage.
{: .block-definition }

### Discrete counterpart with posterior averaging

Why can the endpoint pairs replace samples from $$\hat\varphi_0$$? Let us first consider a finite state space. If

$$
\hat\varphi_t(j)
=
\sum_i K_{0,t}(j\mid i)\hat\varphi_0(i),
$$

we can ask how likely it is that a sample now at state $$j$$ started from state $$i$$. For the bridge, this probability is

$$
p(i\mid j)
=
\frac{K_{0,t}(j\mid i)\hat\varphi_0(i)}
{\hat\varphi_t(j)}.
$$

Both $$\varphi_t$$ and the normalization cancel, so the numerator contains exactly the terms of the sum defining $$\hat\varphi_t(j)$$. Hence, whenever we need an average with these terms as weights, we can take the endpoint pairs that arrive at $$j$$ and average over where they started. The gradient of the logarithm will turn out to be such an average.

### Formal identity from Bayes' rule

In continuous space, the forward potential is an integral instead of a sum,

$$
\hat\varphi_t(x)
=
\int r_{t\mid0}(x\mid x_0)\hat\varphi_0(x_0)dx_0.
$$

At an exact bridge, the joint density of the source endpoint and the state at time $$t$$ is

$$
p_{0,t}^*(x_0,x)
=\hat\varphi_0(x_0)
r_{t\mid0}(x\mid x_0)
\varphi_t(x).
$$

Divide this by $$p_t^*(x)=\hat\varphi_t(x)\varphi_t(x)$$. The backward conditional is

$$
p_{0\mid t}^*(x_0\mid x)
=\frac{
r_{t\mid0}(x\mid x_0)\hat\varphi_0(x_0)
}{\hat\varphi_t(x)}.
$$

To obtain the corrector, we differentiate the logarithm of $$\hat\varphi_t$$ and use this conditional.

$$
\begin{aligned}
\nabla\log\hat\varphi_t(x)
&=
\frac{1}{\hat\varphi_t(x)}
\int \nabla_x r_{t\mid0}(x\mid x_0)
\hat\varphi_0(x_0)dx_0\\
&=
\int
\nabla_x\log r_{t\mid0}(x\mid x_0)
p_{0\mid t}^*(x_0\mid x)dx_0.
\end{aligned}
$$

Thus

$$
\nabla\log\hat\varphi_t(x)
=
\mathbb E_{P^*}\!\left[
\nabla_x\log r_{t\mid0}(x\mid X_0)
\middle|X_t=x
\right].
$$

As in Adjoint Matching, we can learn a conditional average by minimizing a squared error.

$$
\min_{h_t}
\mathbb E_{P^*}\!\left[
\left\lVert
h_t(X_t)-\nabla_{X_t}\log r_{t\mid0}(X_t\mid X_0)
\right\rVert^2
\right].
$$

This is the same as denoising score matching, except that the samples come from the bridge instead of a noising process. It is also the Markovian-projection step used in bridge matching (<span id="cite-shi2023"></span>[Shi et al., 2023](#ref-shi2023)).

ASBS needs only $$t=1$$ because the adjoint terminal condition contains $$\nabla\log\hat\varphi_1(X_1)$$. Its Corrector Matching loss is

$$
\mathcal L_{\mathrm{CM}}(h)
=
\mathbb E_{(X_0,X_1)\sim P^u_{0,1}}\!\left[
\left\lVert
\note{purple}{h(X_1)}{corrector}-\note{gray}{\nabla_{X_1}\log r_{1\mid0}(X_1\mid X_0)}{regression target}
\right\rVert^2
\right].
$$

Here, the endpoint pairs come from the current sampler instead of the bridge. What the regression learns in this case is the subject of the next section.

The regression target is simple to compute. For the zero-drift Gaussian reference used by ASBS, we again need the accumulated variance, now over the whole process,

$$
\kappa_{1\mid0}=\int_0^1\sigma_s^2ds.
$$

Then

$$
r_{1\mid0}(x_1\mid x_0)
=\mathcal N(x_1;x_0,\kappa_{1\mid0}I),
$$

and its score is available in closed form.

$$
\nabla_{x_1}\log r_{1\mid0}(x_1\mid x_0)
=-\frac{x_1-x_0}{\kappa_{1\mid0}}.
$$

In other words, given where a sample ended, the corrector predicts the average displacement back to where it started, divided by the variance.

## Half bridges and alternating endpoint constraints

We now have a circular problem. Adjoint Matching needs the corrector, and Corrector Matching needs endpoint pairs from the bridge, which requires the control. ASBS starts from a wrong corrector and alternates between the two. Why should this converge to the bridge?

Recall that in the discrete case, the bridge was obtained by rescaling the rows and the columns of a matrix. We can find the factors by alternating between the two. First, rescale the rows to match $$\mu$$, then the columns to match $$\nu$$, and repeat. This is called *iterative proportional fitting* (IPF). We will see that the two regressions of ASBS perform exactly these two steps. For distributions over paths, each step is a KL projection with only one of the endpoints fixed, called a *half bridge*.

> **Forward and backward half-bridge projections.** Given a backward law $$Q^{(k-1)}$$, the forward half bridge is
>
> $$
> P^{(k)}
> =\arg\min_{P:\,P_0=\mu}
> D_{\mathrm{KL}}(P\|Q^{(k-1)}).
> $$
>
> Given this forward law, the backward half bridge is
>
> $$
> Q^{(k)}
> =\arg\min_{Q:\,Q_1=\nu}
> D_{\mathrm{KL}}(P^{(k)}\|Q).
> $$
>
> The first projection replaces the source marginal and preserves the forward conditional law given $$X_0$$. The second replaces the terminal marginal and preserves the backward conditional law given $$X_1$$. Their alternating limit is the Schrödinger bridge under the standard IPF assumptions.
{: .block-definition }

### Discrete counterpart with alternating endpoint normalization

For an endpoint matrix $$\pi_{ij}$$, fixing the target rescales each column.

$$
\pi_{ij}^{\mathrm{target}}
=
\pi_{ij}\frac{\nu_j}{\sum_{i'}\pi_{i'j}}.
$$

This sets the column sum to $$\nu_j$$ and preserves the source conditional given the endpoint. Fixing the source rescales each row.

$$
\pi_{ij}^{\mathrm{source}}
=
\pi_{ij}\frac{\mu_i}{\sum_{j'}\pi_{ij'}}.
$$

It sets the row sum to $$\mu_i$$ and preserves the endpoint conditional given the source. Each step usually disturbs the constraint imposed by the other, so we need to repeat them.

Let us apply this to the two-state example, where the weights $$\nu/r_1$$ gave a probability of $$0.64$$ for the first state instead of $$0.8$$. After rescaling the columns to match $$\nu$$ and the rows to match $$\mu$$ again, this probability becomes $$0.74$$, then $$0.79$$, and $$0.80$$ after one more round. In effect, each round multiplies the weight of a state by the ratio between its target probability and its current probability, until the factor of $$14$$ is reached.

### Practical ASBS cycle

In the example, we could rescale the matrix directly. For a diffusion, ASBS trains the two networks in turns instead. It initializes the corrector $$h$$ with zero, i.e., $$h^{(0)}=0$$, where the superscript counts the rounds. Stage $$k$$ then performs the following cycle.

1. Freeze $$h^{(k-1)}$$ and train $$u^{(k)}$$ with Adjoint Matching. Endpoint pairs are supplied by the current stopped-gradient control during this fixed-point optimization.
2. Roll out the updated controlled SDE from fresh $$X_0\sim\mu$$ to obtain $$(X_0,X_1)\sim P_{0,1}^{u^{(k)}}$$.
3. Freeze $$u^{(k)}$$ and train $$h^{(k)}$$ with Corrector Matching on those endpoint pairs and the analytic reference transition score.
4. Use $$h^{(k)}$$ in the terminal adjoint target of the next AM stage.

Because $$h^{(0)}=0$$, the first control only follows the energy. The first corrector then describes where the source and the noise carry the samples under this control, and the next control takes this into account.

### Population meaning of the practical cycle

At first sight, it is not clear how this cycle can be IPF. The Corrector Matching loss contains neither the energy nor the target $$\nu$$. How can it impose the target?

To see this, suppose that each regression is solved exactly. Let $$g_{k-1}$$ be the terminal cost used in stage $$k$$, i.e., $$\nabla g_{k-1}=\nabla E+h^{(k-1)}$$. As we saw above, Adjoint Matching reweights the reference by $$e^{-g_{k-1}}$$ and normalizes from each starting point. The endpoints of the new sampler are therefore distributed as

$$
p^{(k)}(x_0,x_1)
=
A_k(x_0)\,r_{1\mid0}(x_1\mid x_0)\,e^{-g_{k-1}(x_1)},
\qquad
A_k(x_0)=\frac{\mu(x_0)}{Z_{g_{k-1}}(x_0)}.
$$

This has the same form as the bridge, with $$A_k$$ in place of $$\hat\varphi_0$$. Hence, the derivation of Corrector Matching applies without any change, and it learns $$h^{(k)}=\nabla\log\hat\varphi_1^{(k)}$$, where

$$
\hat\varphi_1^{(k)}(x_1)=\int A_k(x_0)\,r_{1\mid0}(x_1\mid x_0)\,dx_0.
$$

Integrating $$p^{(k)}$$ over $$x_0$$ shows that the sampler currently ends at $$p_1^{(k)}=\hat\varphi_1^{(k)}e^{-g_{k-1}}$$. To impose the target, we rescale the columns by $$\nu/p_1^{(k)}$$. The factor $$e^{-g_{k-1}}$$ cancels, and we obtain

$$
q^{(k)}(x_0,x_1)
=
A_k(x_0)\,r_{1\mid0}(x_1\mid x_0)\,
\frac{\nu(x_1)}{\hat\varphi_1^{(k)}(x_1)}.
$$

This is the backward half bridge $$Q^{(k)}$$. We never simulate it. We only need its last factor, which is the weight for the next stage. The corresponding terminal cost is

$$
g_k
=
-\log\frac{\nu}{\hat\varphi_1^{(k)}}
=
E+\log\hat\varphi_1^{(k)}+\log Z,
\qquad
\nabla g_k=\nabla E+h^{(k)}.
$$

This is exactly the target of the next Adjoint Matching stage. In other words, the target $$\nu$$ enters through the energy, and the corrector supplies the only part of the rescaling that the energy does not provide. The next stage then starts from samples of $$\mu$$ and normalizes from each starting point again, which rescales the rows. The initialization $$h^{(0)}=0$$ corresponds to starting from $$g_0=E$$.

We can also write the update in terms of the final distribution of the sampler. Since $$\log\hat\varphi_1^{(k)}=\log p_1^{(k)}+g_{k-1}$$, we have

$$
g_k
=
g_{k-1}+\log\frac{p_1^{(k)}}{\nu}.
$$

Each cycle raises the cost where the sampler puts too much mass and lowers it where it puts too little. When $$p_1^{(k)}=\nu$$, the cost no longer changes, and the sampler is the Schrödinger bridge. These are Theorems 4.1 and 4.2 of the paper.

### Derivation of the preserved conditional laws

We have rescaled rows and columns, whereas the half bridges were defined as KL projections over entire paths. Why are they the same? We split the first KL divergence into the source endpoint and the rest of the path.

$$
\begin{aligned}
D_{\mathrm{KL}}(P\|Q^{(k-1)})
&=D_{\mathrm{KL}}(P_0\|Q_0^{(k-1)})\\
&\quad+
\mathbb E_{X_0\sim P_0}
\left[
D_{\mathrm{KL}}(
P(\cdot\mid X_0)
\|Q^{(k-1)}(\cdot\mid X_0))
\right].
\end{aligned}
$$

Once $$P_0=\mu$$ is imposed, the first term is fixed. The second term is zero if we copy the previous distribution given $$X_0$$. Hence, the forward half bridge replaces the source marginal and keeps everything else, which is the rescaling of the rows.

For the second projection, we split at the terminal endpoint.

$$
\begin{aligned}
D_{\mathrm{KL}}(P^{(k)}\|Q)
&=D_{\mathrm{KL}}(P_1^{(k)}\|Q_1)\\
&\quad+
\mathbb E_{X_1\sim P_1^{(k)}}
\left[
D_{\mathrm{KL}}(
P^{(k)}(\cdot\mid X_1)
\|Q(\cdot\mid X_1))
\right].
\end{aligned}
$$

Now the first term is fixed by $$Q_1=\nu$$, and the second is zero if we copy $$P^{(k)}(\cdot\mid X_1)$$. This is the rescaling of the columns.

Note that the unknown distribution is the first argument of the KL divergence in one projection and the second argument in the other. This does not matter for the exact solution. If we exchange the arguments in the second projection, the KL divergence splits in the same way, and we copy the same conditional. What determines the solution is which endpoint we fix. The order matters for training, however. The average is taken under the first argument, and we can sample from the current sampler $$P^{(k)}$$, but not from a process that ends at $$\nu$$.

Does the alternation converge? Classical Schrödinger-bridge theory and modern diffusion IPF analyses establish convergence under positivity, absolute-continuity, and integrability conditions (<span id="cite-debortoli2021"></span>[De Bortoli et al., 2021](#ref-debortoli2021)). Theorem 3.2 of the paper applies this to ASBS **provided that every matching stage is solved exactly**. In practice, each stage is only solved approximately, and the theorem does not tell us how the errors accumulate.

## Scope and contributions of ASBS

### What belongs to ASBS

We have used results from several fields. Which part is new?

The bridge and its two potentials, the alternating projections, the control formula, and the path KL divergence are all classical. Adjoint Matching is also prior work, and Adjoint Sampling already used it to sample from an energy, although only for a source that puts all samples at a single point.

The new part is to learn the corrector, which removes the restriction on the source. The paper then shows that the resulting two regressions are exactly the half bridges of IPF. As a result, neither samples from the target nor importance weights are needed, and the source can be any distribution that we can sample from.

### What the experiments establish

Does the freedom to choose the source help in practice? The paper tests multi-well and Lennard–Jones systems, alanine dipeptide, and conformer generation, where one model is trained for many molecules. The conformer experiments are the most relevant to our question, since the harmonic prior places bonded atoms near each other before the process starts. A source at a single point cannot do this.

Across the reported benchmarks, ASBS improves several metrics over the included diffusion samplers. It does not find everything, however. For alanine dipeptide, it matches the most common shapes of the backbone, i.e., the main regions of the Ramachandran plot, but misses some rare ones. The paper also reports broader coverage on a mixture of 40 Gaussians. These results do not tell us how the training cost or the coverage changes with the dimension, the height of the energy barriers, or the number of modes.

### Limitations that matter in use

The derivation also tells us where the method can fail. We go through it once more, from the losses to the samples.

First, consider what the two losses require. Adjoint Matching uses the gradient $$\nabla E(X_1)$$, so the energy must be differentiable. Both losses also use the reference in closed form, i.e., the score of $$r_{1\mid0}$$ and the distribution of $$X_t$$ between two endpoints. We may choose any source, but not any reference. The paper uses Gaussian noise without a drift.

Second, we assumed that every regression is solved exactly. In practice, the networks are trained for a finite number of steps on finite batches, and the SDE is simulated with finite steps. Each stage therefore passes its error to the next one, and the convergence theorem does not bound how these errors accumulate.

Third, the training samples come from the sampler itself. If it rarely reaches a mode, there is little signal telling it to go there, which is consistent with the rare shapes missed in alanine dipeptide. Generating new samples at every step is also expensive, so the implementation stores past samples in a replay buffer and reuses them. The price is that these samples come from an older control than the one we analyzed.

Finally, for these reasons, the trained sampler ends near the target, but not exactly at it. If we need exact averages, we should correct the samples, e.g., by the importance weights of the [path-measures post](/blog/2026/path-measures-generative-models/). The paper leaves this for future work, since the weights require the values of the potentials, whereas ASBS only learns their gradients.

## Role of the endpoint corrector

We asked whether we can train a diffusion process to sample from a distribution given only its energy. The energy gradient tells us which final states are favorable, but not how the source and the noise already distribute the samples among them. The corrector $$\nabla\log\hat\varphi_1$$ supplies this information.

ASBS learns the control and the corrector by two regressions, whose targets only require the energy, the reference, and samples from the current model. If each regression is solved exactly, alternating them rescales the rows and the columns of the endpoint distribution in turn, until the process starts from $$\mu$$ and ends at $$\nu$$.

---

## References

- <span id="ref-liu2025"></span>Liu, G.-H., Choi, J., Chen, Y., Miller, B. K. & Chen, R. T. Q. (2025). Adjoint Schrödinger Bridge Sampler. [NeurIPS 2025](https://proceedings.neurips.cc/paper_files/paper/2025/hash/174692c52dc84fad2b2e99dd8637ce6a-Abstract-Conference.html). <a href="#cite-liu2025" class="reversefootnote" role="doc-backlink">↩</a>
- <span id="ref-leonard2014"></span>Léonard, C. (2014). A Survey of the Schrödinger Problem and Some of Its Connections with Optimal Transport. [Discrete and Continuous Dynamical Systems A](https://doi.org/10.3934/dcds.2014.34.1533). <a href="#cite-leonard2014" class="reversefootnote" role="doc-backlink">↩</a>
- <span id="ref-havens2025"></span>Havens, A., Miller, B. K., Yan, B., Domingo-Enrich, C., Sriram, A., Wood, B., Levine, D., Hu, B., Amos, B., Karrer, B., Fu, X., Liu, G.-H. & Chen, R. T. Q. (2025). Adjoint Sampling: Highly Scalable Diffusion Samplers via Adjoint Matching. [arXiv:2504.11713](https://arxiv.org/abs/2504.11713). <a href="#cite-havens2025" class="reversefootnote" role="doc-backlink">↩</a>
- <span id="ref-domingo2025"></span>Domingo-Enrich, C., Drozdzal, M., Karrer, B. & Chen, R. T. Q. (2025). Adjoint Matching: Fine-tuning Flow and Diffusion Generative Models with Memoryless Stochastic Optimal Control. [ICLR 2025](https://openreview.net/forum?id=8cftXa1ijb). <a href="#cite-domingo2025" class="reversefootnote" role="doc-backlink">↩</a>
- <span id="ref-shi2023"></span>Shi, Y., De Bortoli, V., Campbell, A. & Doucet, A. (2023). Diffusion Schrödinger Bridge Matching. [NeurIPS 2023](https://proceedings.neurips.cc/paper_files/paper/2023/hash/c428adf74782c2092d254329b6b02482-Abstract-Conference.html). <a href="#cite-shi2023" class="reversefootnote" role="doc-backlink">↩</a>
- <span id="ref-debortoli2021"></span>De Bortoli, V., Thornton, J., Heng, J. & Doucet, A. (2021). Diffusion Schrödinger Bridge with Applications to Score-Based Generative Modeling. [NeurIPS 2021](https://proceedings.neurips.cc/paper/2021/hash/940392f5f32a7ade1cc201767cf83e31-Abstract.html). <a href="#cite-debortoli2021" class="reversefootnote" role="doc-backlink">↩</a>
