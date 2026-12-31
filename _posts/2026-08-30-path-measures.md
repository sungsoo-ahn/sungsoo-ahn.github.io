---
layout: post
title: "Path Measures for Comparing, Reweighting, and Constraining Stochastic Processes"
date: 2026-08-30
last_updated: 2026-12-31
description: "A discrete-to-continuous derivation of path likelihoods, Girsanov control cost, Doob transforms, and Schrödinger bridges."
post_type: tutorial
authors: ["Sungsoo Ahn"]
categories: [generative-modeling]
tags: [incomplete, path-measures, stochastic-processes, girsanov, schrodinger-bridges]
draft: true
sitemap: false
noindex: true
toc:
  sidebar: left
related_posts: false
---

<p style="color: #666; font-size: 0.9em; margin-bottom: 1.5em;">
<em>Note: This post compares the laws of whole trajectories, first for Markov chains and then for diffusions. The discrete parts need only basic probability. The continuous parts use the Itô integral, Itô's lemma, and the quadratic variation, which I introduce in the post on <a href="/blog/2026/ito-calculus/">Itô calculus</a>.</em>
</p>

## Introduction

Most descriptions of a diffusion focus on its time-dependent density $$p_t(x)$$. This density tells us where the process can be at one time, and we call it the *time marginal*.

However, many questions depend on the complete trajectory $$X_{0:T}$$. For example, how often does a particle cross a barrier, and which route does it take? The answers depend on how consecutive states connect.

This distinction became concrete during our work on [transition path sampling with diffusion models](https://openreview.net/forum?id=WQV9kB1qSU). A molecule can stay in one shape for a very long time and then switch quickly to another. We wanted to sample the rare trajectories that make this switch, i.e., we were interested in the distribution of whole trajectories.

I found the same path-space calculation in diffusion guidance, stochastic control, and rare-event sampling, but clear explanations that connect these uses were difficult to find. I therefore wrote this post to build the connection from a discrete Markov chain, since the discrete calculation shows where each continuous-time formula comes from.

Let us first see on a small example what the time marginals miss. Let $$X_0$$ be uniform on the two states $$\{0,1\}$$. Consider two Markov chains with transition matrices

$$
\begin{aligned}
K^{\mathrm{stay}}
&=
\begin{pmatrix}
0.9 & 0.1\\
0.1 & 0.9
\end{pmatrix},\\[0.6em]
K^{\mathrm{switch}}
&=
\begin{pmatrix}
0.1 & 0.9\\
0.9 & 0.1
\end{pmatrix}.
\end{aligned}
$$

The first chain usually stays in its current state. The second chain usually switches states. Both matrices preserve the uniform distribution, so

$$
P(X_k=0)=P(X_k=1)=\frac12
$$

at every time $$k$$ for both chains. Their time marginals are identical.

However, their trajectories are different. For example, the persistent path $$(0,0,0)$$ has probabilities

$$
\begin{aligned}
\frac12(0.9)^2&=0.405,\\
\frac12(0.1)^2&=0.005.
\end{aligned}
$$

respectively. The expected number of switches is also different. Neither quantity follows from the time marginals.

What distinguishes the two chains is their transition probabilities, which determine how the states at different times are coupled. A *path measure* records this missing dependence, since it is the distribution of the whole trajectory.

In this post, we ask three questions about path measures. How different are two of them? For diffusions with the same noise, the answer is Girsanov's theorem. How should we change the dynamics if we prefer some final states over others? This leads to the Doob $$h$$-transform. What if we prescribe the distributions at both ends? This leads to the Schrödinger bridge. We will answer each question in the discrete case first, and the two chains above will be our running example.

## From time marginals to path measures

Before we answer these questions, let us define path measures more precisely. On a time grid, a trajectory is the random vector $$X_{0:N}=(X_0,\ldots,X_N)$$. A time marginal is the distribution of one coordinate. The path measure is the joint distribution of all of them, and we also call it the *path law*.

For a Markov chain with initial distribution $$r_0$$ and transition kernels $$K_k$$, the joint law factorizes as

$$
R(x_{0:N})
=r_0(x_0)
\prod_{k=0}^{N-1}K_k(x_{k+1}\mid x_k).
$$

The product records every local transition. From this joint law, we can compute the average of any quantity that depends on the complete vector, such as the number of switches or the first time at which the chain visits a state.

Diffusions, however, run in continuous time, where a trajectory is a random function instead of a vector. We can no longer describe its law by listing the probability of each path, since one exact continuous path usually has probability zero.

Instead, we can ask where the path is at finitely many times. For times $$0\leq t_0<\cdots<t_n\leq T$$ and measurable sets $$A_0,\ldots,A_n$$, a path law assigns the joint probability

$$
P(X_{t_0}\in A_0,\ldots,X_{t_n}\in A_n).
$$

These events are called *cylinder events*. For continuous paths, their probabilities determine the entire law, including how the states at different times are coupled. This motivates the following definition.

> **Continuous-time path measure.** Let $$\Omega=C([0,T],\mathbb R^d)$$ be the set of continuous paths $$\omega:[0,T]\to\mathbb R^d$$, and let $$\mathcal F$$ be the standard collection of events on it, which is generated by the cylinder events. A path measure $$P$$ is a probability measure on $$(\Omega,\mathcal F)$$, i.e., it assigns a probability to every such event. The coordinate map
>
> $$
> X_t(\omega)=\omega(t)
> $$
>
> gives the process state at time $$t$$.
{: .block-definition }

## Comparing path laws

How different are the stay chain and the switch chain? Their marginals agree at every time, so we have to compare the probabilities that they assign to whole paths. We do this for any two Markov chains and then return to the example. Let $$P$$ and $$R$$ be Markov-chain laws on the same grid. Use $$p_0,Q_k$$ for $$P$$ and $$r_0,K_k$$ for $$R$$. Their path probabilities are

$$
P(x_{0:N})
=p_0(x_0)\prod_{k=0}^{N-1}Q_k(x_{k+1}\mid x_k),
$$

$$
R(x_{0:N})
=r_0(x_0)\prod_{k=0}^{N-1}K_k(x_{k+1}\mid x_k).
$$

Suppose every path with positive probability under $$P$$ also has positive probability under $$R$$. Division gives

$$
\frac{P(x_{0:N})}{R(x_{0:N})}
=
\frac{p_0(x_0)}{r_0(x_0)}
\prod_{k=0}^{N-1}
\frac{Q_k(x_{k+1}\mid x_k)}{K_k(x_{k+1}\mid x_k)}.
$$

For example, let $$P$$ be the stay chain and $$R$$ the switch chain. Every stay multiplies the ratio by $$0.9/0.1 = 9$$, and every switch divides it by 9. The path $$(0,0,0)$$ has two stays, so its ratio is $$81$$, which agrees with $$0.405/0.005$$.

This is the ratio for a single path. To compare the two laws as a whole, we will average over paths, and sums are easier to average than products. We therefore take the logarithm of the local likelihood ratio that each transition contributes,

$$
\ell_k(x,y)
=\log\frac{Q_k(y\mid x)}{K_k(y\mid x)}.
$$

The logarithm of the path ratio is then a sum:

$$
\begin{aligned}
\log\frac{P(x_{0:N})}{R(x_{0:N})}
&=\log\frac{p_0(x_0)}{r_0(x_0)}\\
&\quad+\sum_{k=0}^{N-1}\ell_k(x_k,x_{k+1}).
\end{aligned}
$$

Can we define the same ratio in continuous time? Every single path has probability zero under both laws, so we cannot divide the two probabilities. The situation is the same for two Gaussians, where every single point has probability zero, and yet the ratio of the densities is meaningful. For paths, we can look at the process only at the grid times, take the ratio of the two joint densities as above, and refine the grid.

This ratio has a useful limit only if $$R$$ does not rule out anything that $$P$$ allows. We write $$P\ll R$$ if every event with zero probability under $$R$$ also has zero probability under $$P$$, and say that $$P$$ is *absolutely continuous* with respect to $$R$$. The limit then tells us how much more likely a path is under $$P$$ than under $$R$$.

> **Path likelihood and path-space KL.** If $$P\ll R$$, the limiting ratio, called the Radon–Nikodym derivative,
>
> $$
> L(\omega)=\frac{dP}{dR}(\omega)
> $$
>
> is the path likelihood ratio. For every integrable path functional $$F$$,
>
> $$
> \mathbb E_P[F]
> =
> \mathbb E_R[LF].
> $$
>
> The path-space relative entropy is
>
> $$
> D_{\mathrm{KL}}(P\|R)
> =\mathbb E_P[\log L].
> $$
>
> If $$P\not\ll R$$, then $$D_{\mathrm{KL}}(P\|R)=+\infty$$.
{: .block-definition }

The first identity explains why the ratio is useful in practice. We can simulate $$R$$, weight each path by $$L$$, and obtain averages under $$P$$.

We can now answer how different two Markov chains are by computing their KL divergence. We have to average the log ratio over all paths, but each term of the sum involves only one transition, so we can average them one at a time. Suppose the chain $$P$$ is at state $$x$$ at time $$k$$. The average of the next term is the KL divergence between the two transitions,

$$
\begin{aligned}
d_k(x)
&=\sum_yQ_k(y\mid x)\ell_k(x,y)\\
&=D_{\mathrm{KL}}\!\left(
Q_k(\cdot\mid x)\|K_k(\cdot\mid x)
\right).
\end{aligned}
$$

The state $$x$$ is itself random with distribution $$P_k$$, the time marginal of $$P$$. Averaging over it gives

$$
\mathbb E_P[\ell_k(X_k,X_{k+1})]
=\mathbb E_{X_k\sim P_k}[d_k(X_k)].
$$

Adding up all the terms gives

$$
\begin{aligned}
D_{\mathrm{KL}}(P\|R)
&=\note{gray}{D_{\mathrm{KL}}(p_0\|r_0)}{initial states}\\[2.8em]
&\quad+\note{amber}{\sum_{k=0}^{N-1}
\mathbb E_{X_k\sim P_k}[d_k(X_k)]}{transitions}.
\end{aligned}
$$

In words, the KL divergence between two path laws is the sum of the local KL divergences between their transitions, averaged over the states that $$P$$ visits.

For our two chains, a stay has log ratio $$\log 9$$ and a switch has $$-\log 9$$. In every state, the local KL is therefore $$0.9\log 9 - 0.1\log 9 = 0.8\log 9\approx 1.76$$. After $$N$$ steps, the path-space KL is $$1.76\,N$$, although the KL divergence between the time marginals is zero at every step. This is the difference that the marginals could not see.

## Girsanov's theorem

We now ask the same question for diffusions. For example, guiding the sampler of a diffusion model means adding a term to its drift. How far does this move the process from the original one? The Markov-chain decomposition suggests how to answer this. Over a short time, a diffusion makes a Gaussian transition, so we first compare these transitions and then let the step size go to zero.

Consider the reference and controlled SDEs

$$
\begin{aligned}
\text{reference } R:\quad dX_t&=f_t(X_t)dt+\sigma\,dW_t,\\
\text{controlled } P^u:\quad dX_t&=\left[f_t(X_t)+\note{indigo}{\sigma u_t(X_t)}{control}\right]dt+\sigma\,dW_t.
\end{aligned}
$$

For now, let $$\sigma\in\mathbb R^{d\times d}$$ be constant and invertible. Define $$a=\sigma\sigma^\top$$. The vector $$u_t\in\mathbb R^d$$ is called the *control*. We multiply it by $$\sigma$$ so that it is measured in the same units as the noise, i.e., $$u_t\,dt$$ is added to $$dW_t$$. The drift itself changes by $$\sigma u_t$$.

### Gaussian transition ratios

Euler–Maruyama with step $$\Delta t$$ gives the reference transition

$$
\begin{aligned}
m_k^R(x)&=x+f_k(x)\Delta t,\\
K_k(\cdot\mid x)&=\mathcal N(m_k^R(x),a\Delta t).
\end{aligned}
$$

and the controlled transition

$$
\begin{aligned}
m_k^u(x)
&=x+[f_k(x)+\sigma u_k(x)]\Delta t,\\
Q_k(\cdot\mid x)
&=\mathcal N(m_k^u(x),a\Delta t).
\end{aligned}
$$

The means differ by $$\sigma u_k\Delta t$$. Both covariances equal $$a\Delta t$$.

To write down their ratio, we express an observed step in terms of the noise that the reference process would need to produce it. We subtract the reference drift and divide by $$\sigma$$:

$$
\Delta W_k^R
=\sigma^{-1}
\left[
X_{k+1}-X_k-f_k(X_k)\Delta t
\right].
$$

Under $$R$$, this is the usual noise, a Gaussian with mean zero and covariance $$\Delta t\, I$$. Under $$P^u$$, the same noise would have mean $$u_k\Delta t$$. Expanding the two Gaussian exponents gives

$$
\begin{aligned}
\ell_k(X_k,X_{k+1})
&=u_k(X_k)^\top\Delta W_k^R\\
&\quad-\frac12\lVert u_k(X_k)\rVert^2\Delta t.
\end{aligned}
$$

If the observed noise points in the direction of the control, the step looks more like the controlled process, and the first term is positive. The second term does not depend on the noise. It makes the ratio average to one under $$R$$.

To compare the two processes on average, we also need the local KL. For two Gaussians with the same covariance, it depends only on the difference between the means,

$$
\delta m_k(x)
=m_k^u(x)-m_k^R(x)
=\sigma u_k(x)\Delta t.
$$

$$
\begin{aligned}
d_k(x)
&=\frac12\delta m_k(x)^\top
(a\Delta t)^{-1}\delta m_k(x)\\
&=\frac12\lVert u_k(x)\rVert^2\Delta t.
\end{aligned}
$$

The path-space KL adds up these local costs. Does the total stay finite as the steps get finer? The squared mean difference is of order $$(\Delta t)^2$$, and the inverse covariance contributes $$1/\Delta t$$, so each step costs an amount of order $$\Delta t$$. There are $$T/\Delta t$$ steps, and hence the total cost approaches a finite integral over time.

The cost looks the same for every direction of $$u_k$$, but only because we measure the control in units of the noise. Writing it in terms of the change of the drift itself, $$v_k=\sigma u_k$$, we obtain

$$
\lVert u_k\rVert^2
=v_k^\top a^{-1}v_k.
$$

Changing the drift costs less in a direction where the process has more noise. This makes sense, since a push in a noisy direction is harder to tell apart from the noise.

### Continuous-time limit

Summing the discrete log ratios suggests

$$
\begin{aligned}
\log\frac{dP^u}{dR}
&=\log\frac{dp_0}{dr_0}(X_0)\\
&\quad+\int_0^T u_t^\top dW_t^R\\
&\quad-\frac12\int_0^T\lVert u_t\rVert^2dt.
\end{aligned}
$$

The first sum multiplies each noise increment by the control at the start of the step, so it becomes an [Itô integral](/blog/2026/ito-calculus/#ito-integral). The second sum becomes an ordinary integral over time. This argument is heuristic because we did not show that the sums converge.

To obtain the KL divergence, we need the average of this expression under $$P^u$$. It is tempting to say that the Itô integral averages to zero, but then the KL divergence would be negative. The mistake is that $$W^R$$ is Brownian motion only under $$R$$. To see what happens under $$P^u$$, take one observed step. Under $$R$$, everything beyond the drift $$f\Delta t$$ is noise. Under $$P^u$$, the drift is larger by $$\sigma u\Delta t$$, so part of the same movement was intended:

$$
\Delta W_k^R=u_k\,\Delta t+\Delta W_k^{P^u}.
$$

The path has not changed. We only divide it differently into drift and noise. In continuous time, this becomes

$$
dW_t^R=u_tdt+dW_t^{P^u},
\qquad
W_t^{P^u}
=W_t^R-\int_0^t u_sds.
$$

Girsanov's theorem states conditions under which $$W^{P^u}$$ is indeed Brownian motion under $$P^u$$. Substituting this relation into the log ratio gives

$$
\begin{aligned}
\log\frac{dP^u}{dR}
&=\log\frac{dp_0}{dr_0}(X_0)\\
&\quad+\int_0^T u_t^\top dW_t^{P^u}\\
&\quad+\frac12\int_0^T\lVert u_t\rVert^2dt.
\end{aligned}
$$

Now the Itô integral does average to zero under $$P^u$$. This requires that $$u_t$$ uses the path only up to time $$t$$ and never the noise still to come, in which case we call it *adapted*, and that $$\mathbb E_{P^u}\int_0^T\lVert u_t\rVert^2dt$$ is finite. Hence,

$$
\begin{aligned}
D_{\mathrm{KL}}(P^u\|R)
&=D_{\mathrm{KL}}(p_0\|r_0)\\
&\quad+\frac12
\mathbb E_{P^u}\!\left[
\int_0^T\lVert u_t\rVert^2dt
\right].
\end{aligned}
$$

This is the continuous counterpart of the sum of local KL divergences, and the factor $$\frac{1}{2}$$ is the one from the Gaussian KL. In the log ratio, changing from $$W^R$$ to $$W^{P^u}$$ only flipped its sign: the noise leans toward $$u$$ under $$P^u$$ and contributes $$+\lVert u\rVert^2dt$$ on average, which turns $$-\frac12\lVert u\rVert^2dt$$ into $$+\frac12\lVert u\rVert^2dt$$.

The following theorem makes this argument precise. It also allows $$\sigma$$ to depend on the state and the time.

> **Girsanov change of drift.** Under $$R$$, suppose
>
> $$
> dX_t=f_t(X_t)dt+\sigma_t(X_t)dW_t^R,
> $$
>
> with $$\sigma_t(X_t)$$ invertible, so that the noise can be recovered from the path. Let $$u_t$$ be adapted (more precisely, progressively measurable) and suppose Novikov's condition holds:
>
> $$
> \mathbb E_R\!\left[
> \exp\!\left(
> \frac12\int_0^T\lVert u_t\rVert^2dt
> \right)
> \right]<\infty.
> $$
>
> For equal initial laws, define
>
> $$
> \begin{aligned}
> \log\frac{dP^u}{dR}
> &=\int_0^T u_t^\top dW_t^R\\
> &\quad-\frac12\int_0^T\lVert u_t\rVert^2dt.
> \end{aligned}
> $$
>
> Then $$W_t^{P^u}=W_t^R-\int_0^t u_sds$$ is Brownian motion under $$P^u$$, and
>
> $$
> \begin{aligned}
> dX_t
> &=\left[f_t(X_t)+\sigma_t(X_t)u_t\right]dt\\
> &\quad+\sigma_t(X_t)dW_t^{P^u}.
> \end{aligned}
> $$
{: .block-definition }

What is Novikov's condition for? If the control is too large, the weights $$dP^u/dR$$ may no longer average to one, and then they do not define a probability distribution. The condition rules this out. Note that the control may depend on the entire observed past, although in most applications it depends only on the current state, i.e., $$u_t(X_t)$$. Standard statements give additional technical conditions (<span id="cite-oksendal2003"></span>[Øksendal, 2003](#ref-oksendal2003)).

We changed only the drift. Can we compare two diffusions with different noise in the same way? The discrete calculation shows what goes wrong.

> **Why the diffusion coefficient stays fixed.** In one dimension, compare the steps of a process $$dX_t=\widetilde\sigma\,dW_t$$ with those of the reference $$dX_t=\sigma\,dW_t$$, and let $$\rho=\widetilde\sigma^2/\sigma^2$$. The KL divergence of one step is
>
> $$
> \tfrac12\left(\rho-1-\log\rho\right),
> $$
>
> which does not depend on $$\Delta t$$. If $$\rho\neq 1$$, the sum over $$T/\Delta t$$ steps grows without limit. The reason is that a path reveals its noise level. As we saw for [squared kicks](/blog/2026/ito-calculus/#squared-kicks-add-up-to-time), the sum of the squared steps of a path converges to its quadratic variation, which is $$\widetilde\sigma^2T$$ for the first process and $$\sigma^2T$$ for the reference. The two laws therefore put all their probability on two sets of paths that do not overlap. Such laws are called *singular*, and their KL divergence is infinite, even though their Gaussian densities overlap at every fixed time.
{: .block-note }

## Doob h-transform

Girsanov's theorem tells us the cost of a control that we already have. Usually, we have the opposite problem. We know which outcomes we want, e.g., images that match a label or molecules that reach a target shape, and we need to find the control.

Let $$w(x)\geq 0$$ assign a weight to the terminal state $$x$$, where a larger weight means a more desirable outcome. If we are given a cost $$C(x)$$ instead, we can use $$w(x)=e^{-C(x)}$$. The simplest way to express the preference is to reweight each path of the reference process by the weight of its last state:

$$
\frac{dP^{\mathrm{tilt}}}{dR}
=\frac{\noteup{purple}{w(X_T)}{weight of the last state}}{Z},
\qquad
Z=\mathbb E_R[w(X_T)],
$$

where we assume that $$Z$$ is positive and finite. This defines a new path law, but it does not tell us how to simulate it. The weight is known only at time $$T$$, whereas the process has to choose each step earlier, from its current state. What it can use is the weight that it expects to receive in the end,

$$
h_t(x)=\mathbb E_R[w(X_T)\mid X_t=x],
$$

which we call the *backward weight*.

The reweighting also changes where the paths start. In general, the time marginal of a reweighted law at $$x$$ is the reference marginal times the average weight of the paths through $$x$$, which follows from the reweighting identity with $$F=\mathbf 1\{X_t\in A\}$$. For $$t=0$$, the average weight is $$h_0(x)/Z$$, so

$$
P_0^{\mathrm{tilt}}(dx)
=r_0(dx)\frac{h_0(x)}{Z}.
$$

In other words, starting points with a better prospect are chosen more often. In a sampler, however, we usually want to keep the initial distribution, e.g., the Gaussian noise from which a diffusion model starts. We can keep it by normalizing the weights separately for each starting point:

$$
\frac{dP^h}{dR}
=\frac{w(X_T)}{h_0(X_0)}.
$$

Given $$X_0$$, this ratio averages to one, so $$P^h$$ has the same initial distribution as $$R$$. This requires $$h_0(X_0)>0$$, i.e., every starting point must have some chance of a positive weight.

### Discrete derivation

We now look for transitions that generate $$P^h$$. Consider the reference Markov chain

$$
R(x_{0:N})
=r_0(x_0)
\prod_{k=0}^{N-1}K_k(x_{k+1}\mid x_k).
$$

These transitions will depend on the backward weight, so we first compute it. At the last step, it is the weight itself, $$h_N(x)=w(x)$$. At any earlier step, we average over the next state, which gives the recursion

$$
h_k(x)
=\sum_yK_k(y\mid x)h_{k+1}(y).
$$

Starting from the end, this carries the preference back to every earlier time. The process should then prefer next states with a larger expected weight, so we multiply each transition probability by $$h_{k+1}(y)$$ and normalize:

$$
K_k^h(y\mid x)
=\note{gray}{K_k(y\mid x)}{reference}\,
\frac{\noteup{purple}{h_{k+1}(y)}{expected weight}}{\note{gray}{h_k(x)}{normalization}}.
$$

By the recursion, $$h_k(x)$$ is the right normalization:

$$
\begin{aligned}
\sum_yK_k^h(y\mid x)
&=\frac{1}{h_k(x)}
\sum_yK_k(y\mid x)h_{k+1}(y)\\
&=1.
\end{aligned}
$$

Does this local rule produce the path law $$P^h$$ that we wanted? Multiplying the transformed transitions gives

$$
\begin{aligned}
P^h(x_{0:N})
&=r_0(x_0)
\prod_{k=0}^{N-1}K_k^h(x_{k+1}\mid x_k)\\
&=R(x_{0:N})
\prod_{k=0}^{N-1}
\frac{h_{k+1}(x_{k+1})}{h_k(x_k)}\\
&=R(x_{0:N})
\frac{w(x_N)}{h_0(x_0)}.
\end{aligned}
$$

Every intermediate $$h_k$$ appears once in a numerator and once in a denominator. What remains is the weight of the last state, normalized for the starting point, which is exactly $$P^h$$. If we start from $$r_0(x)h_0(x)/Z$$ instead of $$r_0(x)$$, the same transitions generate $$P^{\mathrm{tilt}}$$. The two laws differ only in where they start.

An important special case is to require that the process ends in a set $$B$$. We choose $$w(x)=1$$ inside $$B$$ and zero outside, and then $$h_k(x)$$ is the probability that the reference process ends in $$B$$ from the current state.

For example, start the stay chain at 0 and require that it is at 1 after two steps. With one step left, the chance to end at 1 is $$h_1(0)=0.1$$ from state 0 and $$h_1(1)=0.9$$ from state 1. At the start, it is $$h_0(0)=0.9\cdot 0.1+0.1\cdot 0.9=0.18$$. The probability of switching in the first step therefore rises from $$0.1$$ to $$0.1\cdot 0.9/0.18=0.5$$. If the chain has not switched by then, it switches in the second step with probability $$0.1\cdot 1/0.1=1$$. The future requirement has become a rule for each step.

### Continuous derivation

For a diffusion, we would like to express the same rule as a change of the drift. Let the reference diffusion be

$$
\begin{aligned}
dX_t&=f_t(X_t)dt+\sigma_t(X_t)dW_t,\\
a_t(x)&=\sigma_t(x)\sigma_t(x)^\top.
\end{aligned}
$$

Over a short step, its transition is approximately $$\mathcal N(x+f_t\Delta t,\,a_t\Delta t)$$. The discrete rule multiplies this density by $$h(y)/h(x)$$. For a nearby point $$y$$, we can approximate

$$
\frac{h_t(y)}{h_t(x)}
\approx
\exp\!\left(\nabla\log h_t(x)^\top(y-x)\right).
$$

If we multiply a Gaussian density by the exponential of a linear function, we only move its mean by the covariance times the slope. Here, this is $$a_t\nabla\log h_t\,\Delta t$$. Hence, the drift should gain the term $$a_t\nabla\log h_t$$, and the noise should not change.

This argument ignored that $$h$$ also changes with time and that the approximation has a second-order error. To check that they do not matter, we follow the average of an arbitrary smooth function $$\phi$$ over a short step. We write

$$
K_{t,s}\phi(x)=\mathbb E_R[\phi(X_s)\mid X_t=x]
$$

for the average of $$\phi$$ at time $$s$$ when the process starts from $$x$$ at time $$t$$. The $$dt$$ part of [Itô's lemma](/blog/2026/ito-calculus/#itos-lemma) tells us how this average changes:

$$
K_{t,t+\Delta t}\phi(x)
=\phi(x)+\Delta t\,\mathcal L_t\phi(x)+o(\Delta t),
$$

where

$$
\begin{aligned}
\mathcal L_t\phi(x)
&=f_t(x)^\top\nabla\phi(x)\\
&\quad+\frac12\operatorname{tr}\!\left(
a_t(x)\nabla^2\phi(x)
\right)
\end{aligned}
$$

and $$\nabla^2\phi$$ is the matrix of second derivatives. The operator $$\mathcal L_t$$ is called the *generator* of the diffusion. It is the average rate of change of $$\phi$$ when the process is at $$x$$. We can read off the diffusion from it, since the drift multiplies the first derivatives and the covariance multiplies the second derivatives.

The transformed transition involves $$h$$ at both ends of the step, so we first need to know how $$h_t$$ changes with time. As in the discrete recursion, $$h_t(x)$$ is the average of $$h_{t+\Delta t}$$ after a short step. Expanding this average gives

$$
\begin{aligned}
h_t(x)
&=K_{t,t+\Delta t}h_{t+\Delta t}(x)\\
&=h_t(x)+\Delta t\left(\partial_t h_t+\mathcal L_t h_t\right)(x)+o(\Delta t).
\end{aligned}
$$

The two sides can agree only if the term of order $$\Delta t$$ is zero, so the backward weight satisfies

$$
\partial_t h_t+\mathcal L_t h_t=0,
\qquad
h_T=w.
$$

This is the *backward Kolmogorov equation*. In words, $$h_t(X_t)$$ is our best prediction of the final weight, and a best prediction does not change on average.

We now apply the transformed transition to $$\phi$$. In the discrete case, we multiplied by $$h_{k+1}(y)/h_k(x)$$, so

$$
K_{t,t+\Delta t}^h\phi(x)
=\frac{1}{h_t(x)}
K_{t,t+\Delta t}(h_{t+\Delta t}\phi)(x).
$$

Expanding the right side in the same way gives

$$
\begin{aligned}
K_{t,t+\Delta t}^h\phi(x)
&=\phi(x)\\
&\quad+\frac{\Delta t}{h_t(x)}
\partial_t(h_t\phi)(x)\\
&\quad+\frac{\Delta t}{h_t(x)}
\mathcal L_t(h_t\phi)(x)\\
&\quad+o(\Delta t).
\end{aligned}
$$

To simplify this, we apply the generator to the product $$h_t\phi$$. Its second derivatives produce a mixed term:

$$
\mathcal L_t(h_t\phi)
=h_t\mathcal L_t\phi
+\phi\mathcal L_t h_t
+(\nabla h_t)^\top a_t\nabla\phi.
$$

By the backward equation, the terms $$\phi(\partial_t h_t+\mathcal L_t h_t)$$ add up to zero. After dividing by $$h_t$$, the remaining terms of order $$\Delta t$$ give the generator of the transformed process:

$$
\mathcal L_t^h\phi
=\mathcal L_t\phi
+\left(a_t\nabla\log h_t\right)^\top\nabla\phi.
$$

The second derivatives appear as before, so the noise does not change. The new term multiplies the first derivatives, so it is an addition to the drift, as we expected:

$$
b_t^h(x)
=\note{gray}{f_t(x)}{reference drift}+\note{purple}{a_t(x)\nabla\log h_t(x)}{toward larger weights}.
$$

> **Doob h-transform for a diffusion.** Suppose $$h_t$$ is positive for $$t<T$$ and sufficiently smooth. The conditionally normalized law $$P^h$$ satisfies
>
> $$
> \begin{aligned}
> dX_t
> &=b_t^h(X_t)dt\\
> &\quad+\sigma_t(X_t)dW_t^h,
> \end{aligned}
> $$
>
> where $$W^h$$ is Brownian motion under $$P^h$$.
{: .block-definition }

The process is pushed toward states from which it expects a larger weight, and it is pushed harder in the directions where it has more noise.

If you have used guidance in diffusion models, you have already seen this term. Let the reference process be the sampler, so that time runs from noise at $$t=0$$ to a clean sample at $$t=T$$. This is the opposite of the usual convention for the forward process. Suppose that we want samples that match a label or an observation $$c$$, and let $$w(x)=p(c\mid x)$$. Then $$h_t(x)$$ is the probability of $$c$$ given the current noisy state, and $$a_t\nabla\log h_t$$ is the term added in classifier guidance. The guidance is exact if we know $$h_t$$. In practice, we have to approximate it (<span id="cite-denker2024"></span>[Denker et al., 2024](#ref-denker2024)).

### Brownian bridge

There are few cases in which we can compute $$h_t$$ exactly. One of them is Brownian motion that has to arrive at a given point. Start with

$$
dX_t=\sqrt{\varepsilon}\,dW_t
$$

and condition on $$X_T=y$$. The probability of hitting one exact point is zero, so we cannot use it as the weight directly. Instead, we first require that the process ends in a small ball around $$y$$. Then $$h_t(x)$$ is the probability of ending in this ball, which is approximately its volume times the density of $$X_T$$ at $$y$$ given $$X_t=x$$. The volume cancels in the ratio $$h_t(X_t)/h_0(X_0)$$, so we can let the ball shrink to the point and use the density itself as the backward weight. As a function of $$x$$, it is

$$
h_t(x)
\propto
\exp\!\left(
-\frac{\lVert y-x\rVert^2}{2\varepsilon(T-t)}
\right).
$$

Here, $$a_t=\varepsilon I$$, so the change of the drift is

$$
\varepsilon\nabla\log h_t(x)
=\frac{y-x}{T-t}.
$$

The conditioned process therefore satisfies

$$
dX_t
=\note{purple}{\frac{y-X_t}{T-t}dt}{toward $y$}
+\note{teal}{\sqrt{\varepsilon}\,dW_t^h}{noise}.
$$

The drift is the remaining distance divided by the remaining time, i.e., the constant velocity that would bring the process to $$y$$ exactly on time. Interestingly, the noise level cancels. With more noise, $$\log h_t$$ becomes flatter, but the covariance in front of its gradient grows by the same factor.

Note that the likelihood ratio $$h_t(X_t)/h_0(X_0)$$ compares the bridge with the reference only up to a time $$t<T$$. On the full interval, the bridge ends at $$y$$ with probability one, whereas the reference does so with probability zero. The two laws are then singular, and their KL divergence is infinite. Forcing a diffusion to hit an exact point is infinitely expensive, which we can also see from the drift, since it grows without limit near $$T$$.

## Schrödinger bridges

So far, we have expressed a preference over the final states. What if we need the process to start from one given distribution and end in another? This is what we ask of a generative model, which should start from noise and end in the data distribution.

Can we achieve this with a single terminal weight? Take one step of the stay chain, which starts from the uniform distribution, and suppose that it should end at 0 and 1 with probabilities $$0.2$$ and $$0.8$$. The reference ends in each state with probability $$0.5$$, so we choose the weights $$w(0)=0.2/0.5=0.4$$ and $$w(1)=0.8/0.5=1.6$$. The global tilt $$P^{\mathrm{tilt}}$$ then ends as required, but it starts from $$(0.26, 0.74)$$ instead of $$(0.5, 0.5)$$. If we normalize the weights for each starting point, the start is uniform again, but $$P^h$$ ends in $$(0.36, 0.64)$$. Correcting one end disturbs the other. We need one factor for each end, chosen together.

The two end distributions alone do not determine the process, since many processes share them. Among these, we would like the one that stays as close as possible to the reference.

> **Schrödinger bridge.** Let $$R$$ be a reference path measure. Let $$\mu$$ and $$\nu$$ be prescribed distributions at times $$0$$ and $$T$$. The dynamic Schrödinger problem is
>
> $$
> P^*
> =\arg\min_{\substack{P_0=\mu\\P_T=\nu}}
> D_{\mathrm{KL}}(P\|R).
> $$
>
> Suppose that at least one path law with these endpoints has a finite KL divergence from $$R$$. Under suitable positivity and integrability conditions, the minimizer is unique and has density
>
> $$
> \frac{dP^*}{dR}
> =\widehat\varphi_0(X_0)\varphi_T(X_T)
> $$
>
> for two nonnegative functions $$\widehat\varphi_0$$ and $$\varphi_T$$.
{: .block-definition }

The reference law describes how the process should move locally, and the endpoint laws describe where the paths start and finish (<span id="cite-leonard2014"></span>[Léonard, 2014](#ref-leonard2014)). Why does the solution consist of exactly two factors, one for each end? We derive this in two steps, first for the endpoints alone and then for the complete paths.

### Matrix scaling

Let us forget the path between the endpoints for a moment and assume that there are finitely many states. We write the reference probabilities of each pair of endpoints as a matrix with positive entries,

$$
M_{ij}=R(X_0=i,X_T=j).
$$

We look for a *coupling* $$\pi$$, i.e., a joint distribution of the two endpoints, with row sums $$\mu_i$$ and column sums $$\nu_j$$. The closest coupling to $$M$$ solves

$$
\min_{\pi}
\sum_{i,j}\pi_{ij}\log\frac{\pi_{ij}}{M_{ij}}
$$

subject to

$$
\sum_j\pi_{ij}=\mu_i,
\qquad
\sum_i\pi_{ij}=\nu_j.
$$

We introduce a Lagrange multiplier for each constraint, $$\alpha_i$$ for the rows and $$\beta_j$$ for the columns. Setting the derivative with respect to $$\pi_{ij}$$ to zero gives

$$
\log\frac{\pi_{ij}}{M_{ij}}
+1-\alpha_i-\beta_j=0.
$$

Hence, $$\log(\pi_{ij}/M_{ij})$$ is the sum of a term that depends only on $$i$$ and a term that depends only on $$j$$. The solution therefore has the form

$$
\pi_{ij}^*=a_iM_{ij}b_j
$$

for two positive vectors $$a$$ and $$b$$. These are the two factors, one that corrects the start and one that corrects the end.

### Conditional reference bridges

What about the path between the endpoints? To separate the two, we first draw the endpoints and then the route between them. Write $$P^{x,y}$$ for the conditional path law given $$X_0=x$$ and $$X_T=y$$. Define $$R^{x,y}$$ in the same way. Then

$$
P(d\omega)
=P_{0,T}(dx,dy)P^{x,y}(d\omega).
$$

The KL divergence splits in the same way as for the Markov chains, into the KL divergence of the first choice and the average KL divergence of the second:

$$
\begin{aligned}
D_{\mathrm{KL}}(P\|R)
&=\note{purple}{D_{\mathrm{KL}}(P_{0,T}\|R_{0,T})}{endpoints}\\[2.8em]
&\quad+
\note{gray}{\mathbb E_{(x,y)\sim P_{0,T}}\!\left[
D_{\mathrm{KL}}(P^{x,y}\|R^{x,y})
\right]}{routes between them}.
\end{aligned}
$$

The constraints concern only the endpoints, i.e., the first term. Changing the route between two given endpoints only increases the second term and does not help to satisfy the constraints. The optimum therefore keeps the routes of the reference,

$$
(P^*)^{x,y}=R^{x,y}.
$$

It only changes how often each pair of endpoints is chosen. The problem over path laws thus reduces to the problem over couplings that we have just solved,

$$
P_{0,T}^*
=\arg\min_{\pi\in\Pi(\mu,\nu)}
D_{\mathrm{KL}}(\pi\|R_{0,T}),
$$

where $$\Pi(\mu,\nu)$$ is the set of joint distributions with marginals $$\mu$$ and $$\nu$$. This gives the two factors in the density of $$P^*$$.

### Schrödinger potentials

We now know the density of the bridge, but to simulate it, we need its drift. For a single terminal weight, we found the drift by carrying the weight backward in time. We do the same with the terminal factor, and carry the initial factor forward:

$$
\varphi_t(x)
=\mathbb E_R[\varphi_T(X_T)\mid X_t=x],
$$

$$
\widehat\varphi_t(x)
=\mathbb E_R[\widehat\varphi_0(X_0)\mid X_t=x].
$$

These functions are called the *Schrödinger potentials*. Together, they give the time marginals of the bridge. Recall that the marginal of a reweighted law is the reference marginal times the average weight of the paths through $$x$$. If $$R$$ is a Markov process, its past and future are independent given $$X_t$$, so the average of the product is the product of the averages:

$$
\begin{aligned}
\frac{dP_t^*}{dR_t}(x)
&=\mathbb E_R[\widehat\varphi_0(X_0)\varphi_T(X_T)\mid X_t=x]\\
&=\widehat\varphi_t(x)\varphi_t(x).
\end{aligned}
$$

If $$r_t$$ is the reference marginal density, then

$$
p_t^*(x)
=\widehat\varphi_t(x)\varphi_t(x)r_t(x).
$$

The two factors have to be chosen such that the marginals at both ends are the prescribed ones,

$$
\mu(x)
=\widehat\varphi_0(x)\varphi_0(x)r_0(x),
$$

$$
\nu(y)
=\widehat\varphi_T(y)\varphi_T(y)r_T(y).
$$

Each equation contains both factors, which is why we cannot solve them separately.

Suppose for now that we have found the two factors. We can then read off the dynamics. Using the first equation to replace $$\widehat\varphi_0$$, we obtain

$$
\frac{dP^*}{dR}
=\widehat\varphi_0(X_0)\varphi_T(X_T)
=\frac{\mu(X_0)}{r_0(X_0)}\cdot
\frac{\varphi_T(X_T)}{\varphi_0(X_0)}.
$$

The first ratio changes the initial distribution from $$r_0$$ to $$\mu$$. The second ratio is exactly the density of the Doob transform with terminal weight $$w=\varphi_T$$ and backward weight $$h_t=\varphi_t$$. Hence, the bridge starts from $$\mu$$ and moves with the drift

$$
b_t^*(x)
=\note{gray}{f_t(x)}{reference drift}+\note{purple}{a_t(x)\nabla\log\varphi_t(x)}{toward the endpoint},
$$

i.e., it follows the SDE

$$
\begin{aligned}
dX_t
&=b_t^*(X_t)dt\\
&\quad+\sigma_t(X_t)dW_t^*.
\end{aligned}
$$

### Iterative proportional fitting

It remains to find the two factors. In the example at the start of this section, correcting the end disturbed the start, and correcting the start disturbed the end. What happens if we simply keep going? *Iterative proportional fitting* alternates between the two corrections. Each time, it looks for the closest path law that satisfies one of the constraints. Starting from $$P^{(0)}=R$$, this gives

$$
P^{(2n+1)}
=\arg\min_{P:\,P_T=\nu}
D_{\mathrm{KL}}(P\|P^{(2n)}),
$$

$$
P^{(2n+2)}
=\arg\min_{P:\,P_0=\mu}
D_{\mathrm{KL}}(P\|P^{(2n+1)}).
$$

Why is each of these problems easy to solve? For the first one, draw the terminal state first and then the rest. The KL divergence splits into a part for the terminal state and a part for the rest given the terminal state. The constraint fixes the first part, and we can make the second part zero by not changing anything given the terminal state. For the endpoint coupling, this means that we only rescale the columns:

$$
\pi^{(2n+1)}(x,y)
=\pi^{(2n)}(x,y)
\frac{\nu(y)}{\pi_T^{(2n)}(y)}.
$$

Summing over $$x$$ gives the required terminal marginal $$\nu$$. In the same way, the next step only rescales the rows:

$$
\pi^{(2n+2)}(x,y)
=\pi^{(2n+1)}(x,y)
\frac{\mu(x)}{\pi_0^{(2n+1)}(x)}.
$$

Each step breaks the other constraint, but less and less. In our example, the end distribution after correcting the start is $$(0.36, 0.64)$$ after the first round, then $$(0.26, 0.74)$$, $$(0.21, 0.79)$$, and $$(0.20, 0.80)$$, as required.

This works in general. Correcting the end moves the current coupling closer to the bridge by exactly the error that it removes: the KL divergence from $$P^*$$ to the current law drops by $$D_{\mathrm{KL}}(\nu\|\pi_T^{(2n)})$$, and similarly for the start. Since a KL divergence cannot become negative, the errors have to go to zero. Moreover, every step multiplies the reference by a function of one endpoint, so the result always has the form $$a_iM_{ij}b_j$$. Once both constraints hold, it is therefore the bridge and not just any coupling with the right marginals.

For images or molecules, we cannot store the coupling as a matrix. However, correcting the end without changing anything given the terminal state means drawing $$X_T$$ from $$\nu$$ and running the current process backward in time. As in diffusion models, this requires the drift of the [reverse-time SDE](/blog/2026/fokker-planck-equation/#the-reverse-time-sde), which can be learned. Diffusion Schrödinger bridge methods alternate between learning the backward and the forward process in this way (<span id="cite-debortoli2021"></span>[De Bortoli et al., 2021](#ref-debortoli2021); <span id="cite-vargas2021"></span>[Vargas et al., 2021](#ref-vargas2021)).

Coming back to the molecule from the introduction, the reference diffusion describes how the molecule naturally moves, and the endpoint laws select its starting and final shapes.

## Conclusion

The opening chains have equal marginals and different path laws because their transition couplings differ. Multiplying the transition ratios gives the likelihood ratio of a path, and averaging its logarithm splits the KL divergence into one local cost per step.

For diffusions with the same noise, the local costs add up to $$\frac12\int\lVert u_t\rVert^2dt$$, which is Girsanov's theorem. The Doob transform turns a preference over the final states into a change of the drift at every time.

Schrödinger bridges extend the same construction to two endpoint constraints. They change how often each pair of endpoints is chosen and keep the routes of the reference between them.

---

## References

- <span id="ref-oksendal2003"></span>Øksendal, B. (2003). Stochastic Differential Equations: An Introduction with Applications, 6th ed. [Springer](https://link.springer.com/book/10.1007/978-3-642-14394-6). <a href="#cite-oksendal2003" class="reversefootnote" role="doc-backlink">↩</a>
- <span id="ref-denker2024"></span>Denker, A., Vargas, F., Padhy, S., et al. (2024). DEFT: Efficient Fine-Tuning of Diffusion Models by Learning the Generalised h-transform. [arXiv:2406.01781](https://arxiv.org/abs/2406.01781). <a href="#cite-denker2024" class="reversefootnote" role="doc-backlink">↩</a>
- <span id="ref-leonard2014"></span>Léonard, C. (2014). A Survey of the Schrödinger Problem and Some of Its Connections with Optimal Transport. [Discrete and Continuous Dynamical Systems A](https://doi.org/10.3934/dcds.2014.34.1533). <a href="#cite-leonard2014" class="reversefootnote" role="doc-backlink">↩</a>
- <span id="ref-debortoli2021"></span>De Bortoli, V., Thornton, J., Heng, J. & Doucet, A. (2021). Diffusion Schrödinger Bridge with Applications to Score-Based Generative Modeling. [NeurIPS 2021](https://proceedings.neurips.cc/paper/2021/hash/940392f5f32a7ade1cc201767cf83e31-Abstract.html). <a href="#cite-debortoli2021" class="reversefootnote" role="doc-backlink">↩</a>
- <span id="ref-vargas2021"></span>Vargas, F., Thodoroff, P., Lamacraft, A. & Lawrence, N. D. (2021). Solving Schrödinger Bridges via Maximum Likelihood. [arXiv:2106.02081](https://arxiv.org/abs/2106.02081). <a href="#cite-vargas2021" class="reversefootnote" role="doc-backlink">↩</a>
