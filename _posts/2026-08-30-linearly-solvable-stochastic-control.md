---
layout: post
title: "Why Some Stochastic Optimal Control Problems Become Linear"
date: 2026-08-30
last_updated: 2026-12-31
description: "A formal-first derivation of Bellman equations, HJB, Hopf–Cole linearization, desirability, and path-integral control."
post_type: tutorial
authors: ["Sungsoo Ahn"]
categories: [generative-modeling]
tags: [incomplete, stochastic-control, hjb, hopf-cole, path-integral-control]
draft: true
sitemap: false
noindex: true
toc:
  sidebar: left
related_posts: false
---

<p style="color: #666; font-size: 0.9em; margin-bottom: 1.5em;">
<em>This tutorial develops linearly solvable stochastic control from finite-state Bellman recursion to continuous-time HJB. It is for machine-learning researchers who know dynamic programming and have seen SDEs. The stochastic calculus we need is introduced in the post on <a href="/blog/2026/ito-calculus/">Itô calculus</a>, and the KL divergence between path distributions in the post on <a href="/blog/2026/path-measures/">path measures</a>. The post identifies when desirability, Feynman–Kac, and controlled diffusion formulas describe the same problem.</em>
</p>

## Introduction

Suppose that a particle moves randomly on a line, and we would like it to end near a point $$y$$ at time $$T$$. We can push the particle, but pushing costs effort. How hard should we push at each position and time?

Pushing now changes where the particle is later, and hence how hard we need to push later. The standard way to handle this is to work backward from the end. If we know the best achievable cost from every position at the next time step, we can find the best push now. Repeating this gives the Bellman recursion, and its continuous-time limit is the Hamilton–Jacobi–Bellman (HJB) equation. In general, both are nonlinear, since we need to solve an optimization problem at every position and time.

Interestingly, for a certain class of costs, we can avoid the optimization entirely. We simulate the particle *without* pushing it, average $$e^{-\text{cost}/\lambda}$$ over the runs, and obtain the best push from the gradient of the logarithm of this average. This works because the exponential of the optimal cost satisfies a *linear* equation. Diffusion samplers often rely on this fact when they guide a reference process toward low-cost or high-probability outcomes.

In this post, I will explain where this linear equation comes from and when it holds. The discrete case already contains the whole idea. A controller changes the transition probabilities of a Markov chain and pays the KL divergence from the original ones. We will first solve this problem and then take the limit of small time steps to return to the particle.

However, not every control problem has this linear form. In continuous time, we need a quadratic control cost, noise that acts in the same directions as the control, and a fixed noise covariance. We will see at which step each of them is used.

## Bellman recursion as one-step optimization

How can we choose a push now if its effect depends on all the later pushes? Bellman's principle says that an optimal plan remains optimal after its first step. The current state contains all the information needed for the remaining decisions. Hence, a long-horizon problem becomes one decision followed by a shorter instance of the same problem. To write this down, we use discrete time and call the push an action $$u$$.

> **Finite-horizon Markov control problem.** Let $$Q_k(dx'\mid x,u)$$ be controlled transition kernels, let $$c_k(x,u)$$ be stage costs, and let $$g(x)$$ be a terminal cost. For an admissible Markov policy $$\pi$$, define
>
> $$
> J_k^\pi(x)
> =\mathbb E^\pi\!\left[
> \sum_{j=k}^{N-1}c_j(X_j,U_j)+g(X_N)
> \ \middle|\ X_k=x
> \right].
> $$
>
> The value function is $$V_k(x)=\inf_\pi J_k^\pi(x)$$. Under the usual measurability and integrability conditions, it satisfies
>
> $$
> V_N(x)=g(x),
> $$
>
> $$
> V_k(x)
> =\inf_u\left\{
> \note{amber}{c_k(x,u)}{cost now}+\note{gray}{\int V_{k+1}(x')Q_k(dx'\mid x,u)}{expected cost later}
> \right\}.
> $$
{: .block-definition }

### Discrete intuition for the cost-to-go

In words, at time $$k$$ the process is in state $$x$$, chooses an action $$u_k$$, pays the cost $$c_k(x,u_k)$$, and samples the next state from $$Q_k(\cdot\mid x,u_k)$$. For our particle, the state is its position, the stage cost is the effort of the push, and the terminal cost $$g$$ is small near $$y$$. The value $$V_k(x)$$ is the total cost we still have to pay from $$x$$ if we act optimally from now on. It is also called the *cost-to-go*.

### Derivation of Bellman recursion by conditioning

Why does the value function satisfy this recursion? Split the sum after the first decision. Once $$u_k$$ and $$X_{k+1}$$ are fixed, the best remaining expected cost is $$V_{k+1}(X_{k+1})$$. The tower property gives

$$
V_k(x)
=
\min_{u_k}
\left\{
c_k(x,u_k)
+
\mathbb E\!\left[
V_{k+1}(X_{k+1})
\mid X_k=x,u_k
\right]
\right\},
$$

with $$V_N=g$$. This is Bellman recursion. It is the repeated use of conditional expectation plus the fact that the current state summarizes the past for future decisions.

Which part of this recursion is nonlinear? For a fixed action, the right-hand side is a constant plus a weighted average of the values $$V_{k+1}$$, so it is linear in $$V_{k+1}$$ up to this constant. The minimum breaks the linearity, since the best action changes when the values change. If we could carry out the minimization in closed form, we might find a better way to write the result.

## KL-regularized transition control and desirability

The minimization is difficult because an action can affect the transition probabilities in a complicated way. We can simplify it by letting the controller choose the next-state distribution itself. The effort is then the KL divergence from the *passive* dynamics, i.e., the transition probabilities without any control.

> **KL-regularized transition control.** At time $$k$$ and state $$x$$, let $$K_k(\cdot\mid x)$$ be a passive transition law. The controller chooses a law $$Q_k(\cdot\mid x)\ll K_k(\cdot\mid x)$$ and solves
>
> $$
> V_k(x)=\note{amber}{q_k(x)}{state cost}+\inf_Q\left\{
> \note{gray}{\int V_{k+1}(x')Q(dx')}{expected cost later}
> +\note{indigo}{\lambda D_{\mathrm{KL}}(Q\|K_k(\cdot\mid x))}{steering cost}
> \right\}.
> $$
>
> For $$\lambda>0$$, the optimizer is
>
> $$
> Q_k^*(dx'\mid x)
> =\frac{K_k(dx'\mid x)e^{-V_{k+1}(x')/\lambda}}
> {\int K_k(dy\mid x)e^{-V_{k+1}(y)/\lambda}}.
> $$
>
> Here, $$q_k(x)$$ is the cost of being in state $$x$$, which we separate from the cost of steering, and $$\lambda$$ is the price of one unit of KL divergence. With the *desirability* $$\varphi_k=e^{-V_k/\lambda}$$, the Bellman equation becomes
>
> $$
> \varphi_k(x)
> =\note{amber}{e^{-q_k(x)/\lambda}}{state cost}\,
> \note{purple}{\int K_k(dx'\mid x)\varphi_{k+1}(x')}{expected desirability}.
> $$
>
> The terminal condition is $$\varphi_N=e^{-g/\lambda}$$.
{: .block-definition }

### Discrete explanation with transition reweighting

What does the desirability measure? Consider a chain that has to reach a goal. Suppose that there is no state cost, which we also call the running cost, and that the terminal cost is zero inside a goal region and infinite outside. Then $$\varphi_N$$ is one inside the region and zero outside, and $$\varphi_k(x)$$ is the probability that the *passive* chain starting from $$x$$ ends in the goal. This probability is the average of the probabilities at the next states, which is exactly the linear recursion above. The value $$V_k(x)=-\lambda\log\varphi_k(x)$$ is the KL price of making success certain. For a general cost, desirability is a softer version of this success probability.

Let us also check the formula with numbers. Take $$\lambda=1$$, no running cost, and two successors with passive probabilities $$(\frac12,\frac12)$$ and future costs $$(0,\ln 3)$$. Their desirabilities are $$(1,\frac13)$$, so the optimal probabilities are $$(\frac34,\frac14)$$, and the desirability of the current state is $$\frac23$$. The total cost is $$-\ln\frac23\approx 0.41$$. Following the passive dynamics costs $$\frac12\ln3\approx0.55$$, and always choosing the cheap successor costs a KL divergence of $$\ln2\approx0.69$$. The optimum is a compromise between the two.

### Derivation of the linear recursion by Gibbs reweighting

Where do these formulas come from? We need to minimize the Bellman objective over all distributions $$Q$$. Fix $$x$$, abbreviate the successor states by $$i$$, and add a multiplier $$\eta$$ for $$\sum_iQ_i=1$$. The part of the Bellman objective that depends on $$Q$$ is

$$
\mathcal J(Q,\eta)
=\sum_iQ_iV_{k+1}(i)
+\lambda\sum_iQ_i\log\frac{Q_i}{K_i}
+\eta\left(\sum_iQ_i-1\right).
$$

At a successor with $$K_i>0$$, stationarity gives

$$
0=\frac{\partial\mathcal J}{\partial Q_i}
=V_{k+1}(i)
+\lambda\left(\log\frac{Q_i}{K_i}+1\right)
+\eta.
$$

Solving for $$Q_i$$ produces a common normalization constant.

$$
Q_i
=K_i e^{-V_{k+1}(i)/\lambda}
e^{-1-\eta/\lambda}.
$$

The constraint $$\sum_iQ_i=1$$ determines that constant. Restoring the state variables, the optimum is

$$
Q_k^*(x'\mid x)
=
\frac{
K_k(x'\mid x)e^{-V_{k+1}(x')/\lambda}
}{
\sum_yK_k(y\mid x)e^{-V_{k+1}(y)/\lambda}
}.
$$

In other words, the passive probability is multiplied by the future desirability and normalized again. This solves the minimization, so we can now remove it from the recursion. Substitution of $$Q_k^*$$ into the one-step objective gives the soft minimum

$$
\min_Q\left\{
\mathbb E_Q[V_{k+1}]
+\lambda D_{\mathrm{KL}}(Q\|K_k)
\right\}
=-\lambda\log\sum_{x'}K_k(x'\mid x)e^{-V_{k+1}(x')/\lambda}.
$$

Therefore Bellman recursion reads

$$
V_k(x)
=q_k(x)
-\lambda\log\sum_{x'}K_k(x'\mid x)e^{-V_{k+1}(x')/\lambda}.
$$

The sum inside the logarithm is linear in $$e^{-V_{k+1}/\lambda}$$, and exponentiating both sides removes the logarithm. With $$\varphi_k=e^{-V_k/\lambda}$$, we obtain

$$
\varphi_k(x)
=
e^{-q_k(x)/\lambda}
\sum_{x'}K_k(x'\mid x)\varphi_{k+1}(x').
$$

The recursion is linear in $$\varphi_{k+1}$$ apart from the known multiplication by the running-cost weight. The optimal kernel can be written as

$$
Q_k^*(x'\mid x)
=
K_k(x'\mid x)
\frac{\varphi_{k+1}(x')}
{\sum_yK_k(y\mid x)\varphi_{k+1}(y)}.
$$

Multiplying the transition probabilities by a positive function and normalizing is called a *Doob $$h$$-transform*. The passive kernel determines the support, i.e., if $$K_k(x'\mid x)=0$$, no finite KL payment can make the transition available. Todorov used this structure to define linearly solvable Markov decision processes (<span id="cite-todorov2006"></span>[Todorov, 2006](#ref-todorov2006)).

So far, we have reweighted one transition at a time. What happens to an entire path? By the recursion, the denominator above equals $$\varphi_k(x)\,e^{q_k(x)/\lambda}$$. When we multiply the optimal transitions along a path, each intermediate $$\varphi_k(x_k)$$ appears once in a numerator and once in a denominator, so they all cancel.

$$
\prod_{k=0}^{N-1}Q_k^*(x_{k+1}\mid x_k)
=
\left[\prod_{k=0}^{N-1}K_k(x_{k+1}\mid x_k)\right]
\frac{1}{\varphi_0(x_0)}
\exp\!\left(-\frac{\sum_{k=0}^{N-1}q_k(x_k)+g(x_N)}{\lambda}\right).
$$

Hence, reweighting each transition by the future desirability is the same as reweighting the whole path once by its total cost. The normalizer $$\varphi_0(x_0)$$ depends on the starting state, which the controller cannot choose. We will use the continuous-time version of this fact later.

How far can the controller deviate from the passive dynamics? The ratio between any two successor probabilities shows how the passive dynamics and the future cost interact. For successors $$x_A$$ and $$x_B$$,

$$
\frac{Q_k^*(x_A\mid x)}{Q_k^*(x_B\mid x)}
=
\frac{K_k(x_A\mid x)}{K_k(x_B\mid x)}
\exp\!\left(
-\frac{V_{k+1}(x_A)-V_{k+1}(x_B)}{\lambda}
\right).
$$

The first factor is the passive odds. The exponential factor changes those odds according to future cost. Hence, a lower-cost successor receives more probability, but a transition forbidden by $$K_k$$ remains forbidden. In other words, control reweights the passive dynamics and does not create new support.

How is this related to our particle, where we push with a force and pay a quadratic effort? Over a short time $$\Delta t$$, a particle takes a Gaussian step. Suppose that the noise has covariance $$a\,\Delta t$$ and that a push $$u$$ shifts the mean by $$Bu\,\Delta t$$, where the matrix $$B$$ says how the push acts on the state. The KL divergence between the steps with and without the push is the squared shift measured in units of the noise,

$$
D_{\mathrm{KL}}(Q\|K)
=
\frac{\Delta t}{2}u^\top B^\top a^\dagger Bu.
$$

Here, $$a^\dagger$$ is the inverse of $$a$$ if the noise acts in every direction. If it does not, $$a^\dagger$$ is the pseudoinverse, which inverts $$a$$ on the directions with noise, and the formula requires that $$Bu$$ lies in these directions. A shift in a direction without noise leads to positions that the passive particle can never reach, so its KL divergence is infinite.

The KL penalty is therefore a quadratic effort, and it is cheap to push in directions with a lot of noise. Conversely, a given effort $$\frac12u^\top Mu\,\Delta t$$ with a positive definite matrix $$M$$ is a KL penalty only if it follows the same rule. As we will see, the condition is $$a=\lambda BM^{-1}B^\top$$.

## Hamilton–Jacobi–Bellman equation as the continuous Bellman limit

The above comparison suggests that the continuous problem becomes linear as well. To verify this, we first need the continuous-time version of the Bellman recursion for a general quadratic effort. The idea is to apply the recursion over a short time interval, expand the value of the next state, and keep every contribution of order $$\Delta t$$. The noise term $$\sigma\,dW$$ and the resulting rules for such expansions are explained in the post on [Itô calculus](/blog/2026/ito-calculus/).

> **Continuous-time control problem and HJB equation.** Consider the controlled diffusion
>
> $$
> dX_s=[f_s(X_s)+\note{indigo}{B_s(X_s)u_s}{control}]ds+\note{teal}{\sigma_s(X_s)dW_s}{noise},
> \qquad a_s=\sigma_s\sigma_s^\top,
> $$
>
> and the value function
>
> $$
> V_t(x)=\inf_u\mathbb E_{t,x}^u\!\left[
> \note{amber}{g(X_T)}{terminal cost}+\int_t^T
> \left(\note{amber}{q_s(X_s)}{state cost}+\note{indigo}{\frac12u_s^\top M_s(X_s)u_s}{control cost}\right)ds
> \right].
> $$
>
> If $$V$$ is a classical solution and $$M_t$$ is positive definite, dynamic programming gives
>
> $$
> \begin{aligned}
> -\partial_tV_t
> =q_t+f_t\cdot\nabla V_t
> +\frac12\operatorname{tr}(a_t\nabla^2V_t)
> +\inf_u\left\{
> \frac12u^\top M_tu+u^\top B_t^\top\nabla V_t
> \right\},
> \end{aligned}
> $$
>
> with terminal condition $$V_T=g$$. The minimizing feedback is $$u_t^*=-M_t^{-1}B_t^\top\nabla V_t$$. Here, $$\mathbb E_{t,x}^u$$ is the average over paths that start from $$x$$ at time $$t$$ under the control $$u$$. For our particle, $$f=0$$, $$q=0$$, and $$B=1$$.
{: .block-definition }

### Discrete counterpart from one short Bellman step

To derive this equation, apply one Bellman step of duration $$\Delta t$$.

$$
\begin{aligned}
V_t(x)=\min_u\Bigl\{&
\left(q_t(x)+\frac12u^\top M_tu\right)\Delta t\\
&+\mathbb E[V_{t+\Delta t}(X_{t+\Delta t})\mid X_t=x,u_t=u]
\Bigr\}.
\end{aligned}
$$

During this step, the state changes by the Euler increment

$$
\Delta X=(f_t+B_tu)\Delta t+\sigma_t\sqrt{\Delta t}\,\epsilon,
\qquad \epsilon\sim\mathcal N(0,I).
$$

Since this increment is small, we can expand the future value around $$(t,x)$$.

$$
\begin{aligned}
V_{t+\Delta t}(x+\Delta X)
&=V_t(x)+\partial_tV_t\Delta t
+\nabla V_t^\top\Delta X\\
&\quad+\frac12\Delta X^\top\nabla^2V_t\Delta X
+o(\Delta t).
\end{aligned}
$$

The noise has zero mean and covariance $$a_t\Delta t$$. Therefore

$$
\mathbb E[\nabla V_t^\top\Delta X]
=
\nabla V_t^\top(f_t+B_tu)\Delta t,
$$

$$
\mathbb E[\Delta X^\top\nabla^2V_t\Delta X]
=
\operatorname{tr}(a_t\nabla^2V_t)\Delta t+o(\Delta t).
$$

Why does a second derivative survive, although we only keep terms of order $$\Delta t$$? The deterministic increment $$(f_t+B_tu)\Delta t$$ has squared size $$O((\Delta t)^2)$$. Its cross term with the noise has mean zero and size $$O((\Delta t)^{3/2})$$. The noise increment has squared size $$O(\Delta t)$$. Therefore only this term remains after division by $$\Delta t$$. This is the same reason why Itô's lemma contains a second derivative.

Substitute these expectations into Bellman recursion, cancel $$V_t(x)$$, divide by $$\Delta t$$, and take the limit. Moving $$\partial_tV_t$$ to the left-hand side gives the HJB equation.

$$
\begin{aligned}
-\partial_tV_t
=q_t+f_t\cdot\nabla V_t
+\frac12\operatorname{tr}(a_t\nabla^2V_t)\\
+\min_u\left\{
\frac12u^\top M_tu
+u^\top B_t^\top\nabla V_t
\right\}.
\end{aligned}
$$

We know the value at the end, $$V_T=g$$, so we solve the equation backward from $$T$$ to $$0$$.

This argument assumes that we can differentiate $$V$$ twice in space and once in time. Value functions can have kinks even for smooth costs, in which case HJB needs a weaker interpretation, called a *viscosity solution*. We will not need it in this post.

### Derivation of the control nonlinearity

As in the discrete case, we would like to remove the minimum. Since the effort is quadratic, we can do this in closed form. Differentiate the expression inside the minimum with respect to $$u$$.

$$
M_tu+B_t^\top\nabla V_t=0.
$$

To obtain the value at the minimum as well, complete the square.

$$
\begin{aligned}
\frac12u^\top M_tu+u^\top B_t^\top\nabla V_t
&=\frac12
\left(u+M_t^{-1}B_t^\top\nabla V_t\right)^\top
M_t
\left(u+M_t^{-1}B_t^\top\nabla V_t\right)\\
&\quad-
\frac12\nabla V_t^\top
B_tM_t^{-1}B_t^\top\nabla V_t.
\end{aligned}
$$

Positive definiteness of $$M_t$$ makes the first term nonnegative and pins down its unique minimizer.

Hence, the minimizing control is

$$
u_t^*
=
-M_t^{-1}B_t^\top\nabla V_t.
$$

We push in the direction in which the cost-to-go decreases, and less so if the push is expensive. The resulting change in the drift is $$B_tu_t^*$$. Substituting the minimizer gives

$$
\begin{aligned}
-\partial_tV_t
=q_t+f_t\cdot\nabla V_t
&-\frac12\nabla V_t^\top
B_tM_t^{-1}B_t^\top\nabla V_t\\
&+\frac12\operatorname{tr}(a_t\nabla^2V_t).
\end{aligned}
$$

All the terms are linear in $$V$$ except for the quadratic term in the gradient. This is what the minimum left behind, and it is the only obstruction to a linear PDE.

## Desirability and the Hopf–Cole transform

In the discrete case, the exponential $$\varphi_k=e^{-V_k/\lambda}$$ made the recursion linear. Can we remove the quadratic term in the same way? With the same exponential, the value is a logarithm of the desirability. The noise term of the HJB equation takes the second derivative of this logarithm, which also contains a quadratic term in the gradient. If the two have the same coefficients, they cancel. This gives a condition on the noise, the control, and the cost.

Note that the control problem in the previous section does not contain $$\lambda$$. We are free to choose it, and the question is whether some constant makes the two terms cancel.

> **Matching condition and Hopf–Cole linearization.** Let $$\lambda>0$$ and suppose
>
> $$
> a_t=\lambda B_tM_t^{-1}B_t^\top.
> $$
>
> Define the positive desirability function by
>
> $$
> \varphi_t(x)=e^{-V_t(x)/\lambda}.
> $$
>
> Then the optimized HJB equation is equivalent to the linear terminal-value problem
>
> $$
> \partial_t\varphi_t
> +\note{gray}{f_t\cdot\nabla\varphi_t}{drift}
> +\note{teal}{\frac12\operatorname{tr}(a_t\nabla^2\varphi_t)}{noise}
> -\note{amber}{\frac{q_t}{\lambda}\varphi_t}{state cost}=0,
> \qquad
> \varphi_T=e^{-g/\lambda}.
> $$
>
> The optimal control and its state-space drift correction are
>
> $$
> u_t^*=\lambda M_t^{-1}B_t^\top\nabla\log\varphi_t,
> \qquad
> B_tu_t^*=a_t\nabla\log\varphi_t.
> $$
{: .block-definition }

### Why the matching condition is restrictive

Is this condition difficult to satisfy? In one dimension with $$B=1$$, noise variance $$a=\sigma^2$$, and effort $$\frac m2u^2$$, it reads $$\sigma^2=\lambda/m$$, so we can always choose $$\lambda=m\sigma^2$$. With several directions, a single $$\lambda$$ has to work for all of them. First, the noise and the control have to act in the same directions. Second, a direction with twice the noise must be half as expensive to push. This is precisely how the KL divergence prices a shift of a Gaussian, i.e., the squared shift divided by twice the variance. The matching condition therefore says that the effort is $$\lambda$$ times a KL divergence, as we stated earlier for a single Gaussian step.

### Derivation of the quadratic cancellation

We now verify the cancellation. For compactness, write $$G_t=B_tM_t^{-1}B_t^\top$$. The condition is then $$a_t=\lambda G_t$$.

The inverse relation $$V_t=-\lambda\log\varphi_t$$ expresses the value in terms of the desirability. Its derivatives are

$$
\partial_tV_t
=
-\lambda\frac{\partial_t\varphi_t}{\varphi_t},
\qquad
\nabla V_t
=
-\lambda\frac{\nabla\varphi_t}{\varphi_t},
$$

$$
\nabla^2V_t
=
-\lambda\frac{\nabla^2\varphi_t}{\varphi_t}
+\lambda\frac{\nabla\varphi_t\nabla\varphi_t^\top}{\varphi_t^2}.
$$

We insert these derivatives into the HJB equation. The quadratic term that the minimum left behind becomes

$$
-\frac{\lambda^2}{2\varphi_t^2}
\nabla\varphi_t^\top
B_tM_t^{-1}B_t^\top
\nabla\varphi_t.
$$

The noise term contains the Hessian of the value, which contributes its own quadratic term.

$$
+\frac{\lambda}{2\varphi_t^2}
\nabla\varphi_t^\top a_t\nabla\varphi_t.
$$

These are the two terms that must cancel. Substituting every derivative into HJB, multiplying by $$\varphi_t/\lambda$$, and moving the linear terms to the left gives an equation that holds for any noise and cost,

$$
\begin{aligned}
\partial_t\varphi_t
+f_t\cdot\nabla\varphi_t
+\frac12\operatorname{tr}(a_t\nabla^2\varphi_t)
-\frac{q_t}{\lambda}\varphi_t
=\note{rose}{\frac{1}{2\varphi_t}
\nabla\varphi_t^\top(a_t-\lambda G_t)\nabla\varphi_t}{must cancel}.
\end{aligned}
$$

The right-hand side gives the exact matching condition. It vanishes when $$a_t=\lambda B_tM_t^{-1}B_t^\top$$. The remaining equation is linear.

$$
\partial_t\varphi_t
+f_t\cdot\nabla\varphi_t
+\frac12\operatorname{tr}(a_t\nabla^2\varphi_t)
-\frac{q_t}{\lambda}\varphi_t
=0,
$$

with terminal condition

$$
\varphi_T(x)=e^{-g(x)/\lambda}.
$$

This exponential change of variables is the Hopf–Cole transform. The HJB and linear desirability equations are two coordinate descriptions of one matched control problem. Kappen's path-integral control derivation makes the same cancellation and its covariance requirement explicit (<span id="cite-kappen2005"></span>[Kappen, 2005](#ref-kappen2005)).

## Feynman–Kac representation of the linear equation

What do we gain from a linear equation? We still have a PDE over all positions and times, which we cannot solve on a grid in high dimensions. In the discrete case, however, the recursion only averaged the desirability over the passive transitions. Repeating it averages over entire passive paths, so we can estimate the result by simulation. The Feynman–Kac formula says that the same holds in continuous time.

> **Feynman–Kac representation.** Let $$R$$ be the distribution over paths of the passive process
>
> $$
> dX_s=f_s(X_s)ds+\sigma_s(X_s)dW_s.
> $$
>
> Suppose the SDE is well posed and the exponential cost is integrable. The solution of
>
> $$
> (\partial_t+\mathcal L_t)\varphi_t
> -\frac{q_t}{\lambda}\varphi_t=0,
> \qquad
> \varphi_T=e^{-g/\lambda},
> $$
>
> has the representation
>
> $$
> \varphi_t(x)
> =\mathbb E_R\!\left[
> \exp\!\left(
> -\frac{g(X_T)+\int_t^Tq_s(X_s)ds}{\lambda}
> \right)
> \ \middle|\ X_t=x
> \right],
> $$
>
> where $$\mathbb E_R$$ is the average over passive paths and $$\mathcal L_t\psi=f_t\cdot\nabla\psi+\frac12\operatorname{tr}(a_t\nabla^2\psi)$$ collects the terms with spatial derivatives.
{: .block-definition }

### Discrete counterpart through repeated passive averaging

Let us first verify the discrete version. Unroll the discrete desirability recursion from time $$k$$ to $$N$$. With terminal value $$\varphi_N(x)=e^{-g(x)/\lambda}$$,

$$
\varphi_k(x)
=
\mathbb E_R\!\left[
\exp\!\left(
-\frac{\sum_{j=k}^{N-1}q_j(X_j)+g(X_N)}{\lambda}
\right)
\middle|X_k=x
\right].
$$

Each backward kernel application adds one passive transition and one running-cost factor. The continuous Feynman–Kac formula replaces the sum by a time integral and the Markov chain by a diffusion.

### Continuous limit of repeated averaging

To pass to the diffusion, we need to be careful about the units of the running cost. In the chain, $$q_j$$ is a cost per step, whereas in the diffusion, $$q_t$$ is a cost per unit time. We therefore set $$q_j(x)=q_{t_j}(x)\,\Delta t$$, and use the Gaussian step without a push as the passive kernel. As the time step decreases, the sum of the running costs converges to a time integral, and the repeated average becomes the average over passive paths in the above definition.

### Derivation with Itô's formula

The limit suggests the formula, and we can verify it directly. The idea is to follow a quantity along a passive path that starts at $$\varphi_t(x)$$, ends at the exponential cost, and does not change on average in between. Along a passive trajectory starting from $$X_t=x$$, define

$$
Y_s
=
\exp\!\left(-\frac{1}{\lambda}
\int_t^sq_r(X_r)dr\right)
\varphi_s(X_s),
\qquad t\leq s\leq T.
$$

To see how it changes, we apply the product rule and [Itô's formula](/blog/2026/ito-calculus/).

$$
\begin{aligned}
dY_s
&=e^{-\lambda^{-1}\int_t^sq_r(X_r)dr}
\left[
\partial_s\varphi_s
+f_s\cdot\nabla\varphi_s
+\frac12\operatorname{tr}(a_s\nabla^2\varphi_s)
-\frac{q_s}{\lambda}\varphi_s
\right]ds\\
&\quad+
e^{-\lambda^{-1}\int_t^sq_r(X_r)dr}
(\nabla\varphi_s)^\top\sigma_s\,dW_s.
\end{aligned}
$$

The bracket is zero by the linear desirability PDE. Only the noise term is left, and its average is zero because each increment $$dW_s$$ is independent of everything before it. Hence, the average of $$Y_s$$ over passive paths does not change with $$s$$. Such a process is called a *martingale*.[^martingale] At the terminal time,

$$
Y_T
=\exp\!\left(
-\frac{g(X_T)+\int_t^Tq_s(X_s)ds}{\lambda}
\right).
$$

At the initial time, $$Y_t=\varphi_t(x)$$. Since the averages at the two times are equal, we obtain the stated formula.

Does this solve the control problem in practice? We have replaced a nonlinear PDE with an average that we can estimate by simulating the passive process, which is called *path-integral control*. However, the average is dominated by the paths with the lowest cost. If the passive process rarely finds them, we need a large number of samples. In our example, this happens when $$y$$ is far from where the particle usually goes.

### Closed-form case with a Gaussian terminal cost

For a quadratic terminal cost, we can compute the average exactly and do not need any samples. This lets us answer the question in the introduction. How hard should we push the particle to bring it near $$y$$? Let

$$
dX_t=u_tdt+\sqrt{\lambda}\,dW_t
$$

and penalize

$$
\mathbb E\!\left[
\frac12\int_t^Tu_s^2ds
+\frac{\kappa}{2}(X_T-y)^2
\right].
$$

A larger $$\kappa$$ asks the particle to end closer to $$y$$. Here $$B=M=1$$ and $$a=\lambda$$, so the matching condition holds. Set $$\tau=T-t$$. Under the passive process,

$$
X_T=x+\sqrt{\lambda\tau}\,\epsilon,
\qquad \epsilon\sim\mathcal N(0,1).
$$

To obtain $$\varphi_t(x)$$, we average $$e^{-\kappa(X_T-y)^2/(2\lambda)}$$ over $$\epsilon$$. Let $$d=x-y$$. Combining the standard-normal density with the exponential terminal cost gives the exponent

$$
\begin{aligned}
\frac{\epsilon^2}{2}
+\frac{\kappa}{2\lambda}
(d+\sqrt{\lambda\tau}\,\epsilon)^2
&=\frac{1+\kappa\tau}{2}
\left(
\epsilon+
\frac{\kappa d\sqrt{\tau/\lambda}}
{1+\kappa\tau}
\right)^2\\
&\quad+
\frac{\kappa d^2}
{2\lambda(1+\kappa\tau)}.
\end{aligned}
$$

The first term integrates as a shifted Gaussian with precision $$1+\kappa\tau$$. It contributes the factor $$(1+\kappa\tau)^{-1/2}$$. The remaining constant stays in the exponential. Therefore the Feynman–Kac integral is

$$
\varphi_t(x)
=
\frac{1}{\sqrt{1+\kappa\tau}}
\exp\!\left[
-\frac{\kappa(x-y)^2}
{2\lambda(1+\kappa\tau)}
\right].
$$

Taking its negative log gives the value

$$
V_t(x)
=
\frac{\lambda}{2}\log(1+\kappa\tau)
+\frac{\kappa(x-y)^2}{2(1+\kappa\tau)}.
$$

The second term is a softened quadratic distance to $$y$$. The first term remains even if the particle is already at $$y$$, since the noise will move it away. The optimal drift can be computed from $$-\partial_xV_t$$ or $$a\partial_x\log\varphi_t$$.

$$
u_t^*(x)
=
-\frac{\kappa(x-y)}{1+\kappa(T-t)}.
$$

The particle is pushed toward $$y$$ in proportion to its distance. If $$\kappa=0$$, there is nothing to gain and we do not push. As $$t\to T$$, the push approaches $$-\kappa(x-y)$$, i.e., we simply follow the terminal cost downhill.

Why is the push weaker far from the terminal time? Since the effort is quadratic, a small push over a long time is cheaper than a large push at the end. For example, as $$\kappa\to\infty$$, the push becomes $$-(x-y)/(T-t)$$, i.e., the constant velocity that arrives at $$y$$ just in time. Interestingly, the push does not depend on $$\lambda$$, i.e., we should push in the same way regardless of the noise. This is a special property of quadratic terminal costs.

## Temperature and path selection

In the above example, $$\lambda$$ determined both the noise and the price of the push. What does $$\lambda$$ do if we keep the passive process and the costs fixed? Recall that in the discrete case, the optimal control reweights whole paths by $$e^{-\text{cost}/\lambda}$$, and that the controller pays $$\lambda$$ times a KL divergence at each step. Along a chain, these divergences add up to the KL divergence between the two distributions over paths. We can therefore study $$\lambda$$ directly at the level of paths. It is also called the *temperature*, since the weight has the same form as a Boltzmann distribution.

> **Temperature in path-space control.** Let $$R$$ be the passive path law from a fixed starting point and let
>
> $$
> C(\omega)=g(X_T)+\int_0^Tq_t(X_t)dt.
> $$
>
> For $$\lambda>0$$ and $$0<Z_\lambda=\mathbb E_R[e^{-C/\lambda}]<\infty$$, define
>
> $$
> \frac{dP_\lambda^*}{dR}
> =\frac{e^{-C/\lambda}}{Z_\lambda}.
> $$
>
> This law uniquely minimizes
>
> $$
> \note{amber}{\mathbb E_P[C]}{expected cost}+\note{indigo}{\lambda D_{\mathrm{KL}}(P\|R)}{distance from the passive law}
> $$
>
> over $$P\ll R$$, i.e., over the distributions that only use paths available to $$R$$. The value is $$-\lambda\log Z_\lambda$$.
{: .block-definition }

### Discrete counterpart with route odds

The minimizer follows from the same calculation as for a single transition, with paths in place of successor states. To see the effect of $$\lambda$$, partition the passive trajectories into two route families $$A$$ and $$B$$. Suppose every path in a family has the same representative cost, with $$C_A<C_B$$. Exponential tilting changes the route odds according to

$$
\frac{P^*(A)}{P^*(B)}
=
\frac{R(A)}{R(B)}
\exp\!\left(
\frac{C_B-C_A}{\lambda}
\right).
$$

A low-cost route that is extremely rare under the reference may still receive little mass unless its cost advantage compensates for that rarity. Temperature $$\lambda$$ controls how strongly cost can overturn the passive preference.

What happens for very small or very large $$\lambda$$? For small $$\lambda$$, factor the minimum cost $$C_{\min}$$ out of the average.

$$
-\lambda\log\mathbb E_R[e^{-C/\lambda}]
=C_{\min}
-\lambda\log\mathbb E_R[e^{-(C-C_{\min})/\lambda}].
$$

Only minimum-cost paths survive in the second expectation as $$\lambda\to0$$. For large $$\lambda$$, expand the exponential and logarithm instead.

$$
-\lambda\log\mathbb E_R[e^{-C/\lambda}]
=\mathbb E_R[C]
-\frac{\operatorname{Var}_R(C)}{2\lambda}
+O(\lambda^{-2}).
$$

Here, $$R$$ and $$C$$ are fixed. (In the Gaussian example, changing $$\lambda$$ also changed the noise of $$R$$, so this expansion does not apply to it.) Thus the high-temperature value approaches the passive mean cost, and the controlled distribution approaches the passive distribution. Temperature continuously interpolates between selecting the cheapest supported paths and accepting the passive ensemble.

Lowering $$\lambda$$ only redistributes probability among paths supported by $$R$$. If $$R(A)=0$$, then exponential reweighting cannot assign positive probability to route $$A$$, regardless of its cost. The low-temperature limit is therefore a minimum over the passive support, not an unconstrained search over every imaginable trajectory.

The two routes also show that a linear equation does not make the optimal control simple. In the Gaussian example, the push was linear in $$x$$, but this is not true in general. Only the equation for $$\varphi$$ is linear. With two routes, the push $$a\nabla\log\varphi$$ has to decide between them depending on where the particle is, so it is highly nonlinear in $$x$$.

## Doob control and path-space KL

We now have two descriptions of the solution. Locally, we push along the gradient of $$\log\varphi$$ at each time. Globally, we reweight entire passive paths by their exponential cost. In the discrete case, multiplying the optimal transitions showed that the two are the same. Is this also true for the diffusion?

> **Doob-controlled diffusion.** Fix a starting pair $$(t,x)$$ and let $$R^{t,x}$$ be the passive diffusion law from that pair. Define
>
> $$
> C_{t,T}=g(X_T)+\int_t^Tq_s(X_s)ds,
> \qquad
> \varphi_t(x)=\mathbb E_{R^{t,x}}[e^{-C_{t,T}/\lambda}].
> $$
>
> The cost-tilted conditional path law is
>
> $$
> \frac{dP^{*,t,x}}{dR^{t,x}}
> =\frac{e^{-C_{t,T}/\lambda}}{\varphi_t(x)}.
> $$
>
> This law is generated by
>
> $$
> dX_s=
> [\note{gray}{f_s(X_s)}{passive drift}+\note{purple}{a_s(X_s)\nabla\log\varphi_s(X_s)}{toward higher desirability}]ds
> +\note{teal}{\sigma_s(X_s)dW_s}{noise}.
> $$
>
> Under the matching condition, this is the optimally controlled diffusion.
{: .block-definition }

### The optimal drift is a Doob transform

To see where the drift comes from, consider a short passive step from $$x$$ to $$x'$$. As in the discrete case, conditioning on the exponential cost multiplies the probability of the step by the future desirability of $$x'$$. For a small step, we can expand the logarithm of the desirability:

$$
\varphi_{t+\Delta t}(x')
\approx\varphi_t(x)\,
\exp\!\left(\nabla\log\varphi_t(x)^\top(x'-x)\right).
$$

The passive step is a Gaussian with covariance $$a_t\,\Delta t$$. Multiplying a Gaussian by an exponential of a linear function does not change its covariance and shifts its mean by the covariance times the slope, i.e., by $$a_t\nabla\log\varphi_t\,\Delta t$$. This is exactly the additional drift in the above definition. If you are familiar with classifier guidance in diffusion models, the calculation is the same, with $$\varphi_t(x)$$ in the role of the classifier $$p(y\mid x_t)$$.

Note that we have not used the matching condition. We only need it to recognize this drift as the optimal control. Insert $$\nabla V_t=-\lambda\nabla\log\varphi_t$$ into the optimal control.

$$
u_t^*
=
\lambda M_t^{-1}B_t^\top\nabla\log\varphi_t.
$$

Multiplying by $$B_t$$ and using the matching condition gives

$$
B_tu_t^*
=
a_t\nabla\log\varphi_t.
$$

This is the same drift. Hence, pushing the particle optimally at each time produces the passive paths reweighted by their total cost.

### Global path KL and local control are the same objective

We have shown that the solutions agree. It remains to compare what we pay. The local problem charges a quadratic effort for each push, whereas the path-level problem charges the KL divergence between path distributions. For a single step, we saw that the two are the same under the matching condition. Adding the steps along a path gives the following result, which is a consequence of *Girsanov's theorem*.

> **Control energy as path-space relative entropy.** Let $$R$$ and $$P^u$$ have the same initial law and diffusion coefficient. Suppose their drifts differ by $$B_tu_t$$, that this correction lies in the range of $$\sigma_t$$, and that the integral below is finite. Then
>
> $$
> D_{\mathrm{KL}}(P^u\|R)
> =\frac12\mathbb E_{P^u}\!\left[
> \int_0^T
> \lVert\sigma_t^\dagger B_tu_t\rVert^2dt
> \right].
> $$
>
> If $$a_t=\lambda B_tM_t^{-1}B_t^\top$$ and different pushes always give different drifts, i.e., $$B_t$$ has full column rank, then
>
> $$
> \lambda D_{\mathrm{KL}}(P^u\|R)
> =\mathbb E_{P^u}\!\left[
> \frac12\int_0^Tu_t^\top M_tu_tdt
> \right].
> $$
{: .block-definition }

The first formula is the sum of the per-step divergences from before. Over a short time $$\Delta t$$, two Gaussian steps with covariance $$a_t\,\Delta t$$ whose means differ by $$B_tu_t\,\Delta t$$ have a KL divergence of $$\frac{\Delta t}{2}u_t^\top B_t^\top a_t^\dagger B_tu_t$$, and we average over the paths of the controlled process because the KL divergence is an average under its first argument.

The second formula says that this equals the effort. The norm can be written in state-space coordinates as

$$
\lVert\sigma_t^\dagger B_tu_t\rVert^2
=u_t^\top B_t^\top a_t^\dagger B_tu_t,
$$

provided $$B_tu_t$$ lies in the range of $$\sigma_t$$. We need to show that this is $$u_t^\top M_tu_t/\lambda$$ under the matching condition. If $$B_t$$ has full column rank, set $$C_t=B_tM_t^{-1/2}$$. Then

$$
a_t=\lambda C_tC_t^\top,
$$

and the pseudoinverse identity $$C_t^\top(C_tC_t^\top)^\dagger C_t=I$$ gives

$$
\lambda B_t^\top a_t^\dagger B_t=M_t.
$$

Consequently, under this compatible parametrization, $$\lambda$$ times the path KL is exactly the quadratic control cost

$$
\mathbb E_{P^u}\!\left[
\frac12\int_0^Tu_t^\top M_tu_t\,dt
\right].
$$

What if several pushes give the same drift? Adding a vector $$z$$ with $$B_tz=0$$ to the push changes neither the drift nor the path distribution, but it changes the effort. Among these pushes, the cheapest one satisfies $$z^\top M_tu_t=0$$ for every such $$z$$, and for this one the effort again equals $$\lambda$$ times the KL divergence. The optimal push has this property automatically, since $$M_tu_t^*=\lambda B_t^\top\nabla\log\varphi_t$$.

We can now write the control problem entirely in terms of path distributions. Adding the state and terminal costs gives

$$
\min_{P\ll R,\;P_0=R_0}
\left\{
\mathbb E_P\!\left[g(X_T)+\int_0^Tq_t(X_t)dt\right]
+\lambda D_{\mathrm{KL}}(P\|R)
\right\}.
$$

The constraint $$P_0=R_0$$ is important when the particle starts from a random position. A push cannot change where the particle starts. Without the constraint, the minimization would move the starting positions toward those with a low cost. With it, we normalize the paths from each starting point separately, as we did in the discrete case, i.e.,

$$
\frac{dP^*}{dR}=\frac{e^{-C/\lambda}}{\varphi_0(X_0)},
$$

and the optimal value is $$\mathbb E_{R_0}[-\lambda\log\varphi_0(X_0)]$$.

This explains why the quadratic terms in the HJB equation cancelled. The problem was a KL-regularized problem over paths from the beginning, and its solution is an exponential reweighting. The Hopf–Cole transform finds the same reweighting starting from the PDE.

There is also a Bayesian reading of this result. If we treat $$R$$ as a prior over paths and $$e^{-C/\lambda}$$ as a likelihood, then $$P^*$$ is the posterior. Finding the optimal push means finding a process that samples from this posterior, which is why this view is called **control as inference**.

## Scope of linearly solvable control

### Neighboring control formalisms

If you look for this problem in the literature, you will find it under several names, depending on which description the authors start from. *Linearly solvable MDPs* start from the discrete KL-penalized problem, *path-integral control* from the average over passive paths, and *KL-regularized control* and *control as inference* from the distribution over paths.

There is also a way to derive the optimal control without any value function. The *stochastic maximum principle* asks how the cost changes when we slightly perturb the control along a path. This leads to an additional process that carries the sensitivity of the cost backward in time, and under sufficient regularity it equals $$\nabla V_t(X_t)$$. It applies to general control problems, so it does not give a linear equation by itself. We will use this idea in the post on the [adjoint Schrödinger bridge sampler](/blog/2026/adjoint-schrodinger-bridge-sampler/).

### Where linearization fails

Recall that the introduction listed three requirements. What goes wrong if we remove one of them?

**Unmatched directions.** If $$a_t\neq\lambda B_tM_t^{-1}B_t^\top$$, the residual

$$
\frac{1}{2\varphi_t}
\nabla\varphi_t^\top
(a_t-\lambda B_tM_t^{-1}B_t^\top)
\nabla\varphi_t
$$

remains in the desirability PDE. For example, consider a particle in two dimensions with unit noise in both directions and effort $$\frac12u_1^2+u_2^2$$. The first direction requires $$\lambda=1$$ and the second requires $$\lambda=2$$, so no single $$\lambda$$ works. If there is no noise at all in a direction that we can push, the pushed paths are impossible under the passive process, and their KL divergence is infinite.

**Nonquadratic control cost.** Minimizing a different convex cost produces its convex conjugate in HJB. For example,

$$
\min_u\left\{\frac14u^4+bu\right\}
=-\frac34\lvert b\rvert^{4/3}.
$$

With $$b=B_t^\top\nabla V_t$$, HJB contains a $$4/3$$-power gradient term rather than a quadratic. The Hessian of $$-\lambda\log\varphi$$ has no matching term to cancel it.

**Controlled diffusion.** If the action changes $$\sigma_t$$, the Hessian term itself depends on the control. The path-level view fails as well. We can measure the size of the noise from a single continuous path by adding up its squared increments. Two processes with different noise can therefore be told apart with certainty, and the KL divergence between them is infinite.

**Hard constraints.** A bound on the push causes a similar problem, even if the effort is quadratic. If $$\lVert u\rVert\leq u_{\max}$$, the unconstrained optimizer $$-M^{-1}B^\top\nabla V$$ must be projected or clipped whenever it exceeds the bound. The value at the minimum then has a different form on the two sides of the threshold, and it is no longer the quadratic term we cancelled.

In all these cases, the Bellman recursion and the HJB equation still hold. We only lose the exponential transform that makes them linear.

## One problem in three coordinate systems

We started with a particle that we would like to bring near $$y$$. We can describe the best way to push it by the value $$V_t$$, i.e., the cost we still have to pay, by the desirability $$\varphi_t=e^{-V_t/\lambda}$$, which is an average over passive paths, or by the distribution over the controlled paths, which is the passive one reweighted by the exponential cost.

Under the matching condition, all three describe the same optimum. This leaves us with three ways to compute it. We can solve the nonlinear equation for the value, estimate an average that may be dominated by rare paths, or learn the push directly with a neural network. Many diffusion samplers follow the last option.

---

## References

- <span id="ref-todorov2006"></span>Todorov, E. (2006). Linearly-Solvable Markov Decision Problems. [NIPS 2006](https://proceedings.neurips.cc/paper/2006/hash/d806ca13ca3449af72a1ea5aedbed26a-Abstract.html). <a href="#cite-todorov2006" class="reversefootnote" role="doc-backlink">↩</a>
- <span id="ref-kappen2005"></span>Kappen, H. J. (2005). Path Integrals and Symmetry Breaking for Optimal Control Theory. [Journal of Statistical Mechanics](https://doi.org/10.1088/1742-5468/2005/11/P11011). <a href="#cite-kappen2005" class="reversefootnote" role="doc-backlink">↩</a>
- <span id="ref-oksendal2003"></span>Øksendal, B. (2003). Stochastic Differential Equations: An Introduction with Applications, 6th ed. [Springer](https://link.springer.com/book/10.1007/978-3-642-14394-6). <a href="#cite-oksendal2003" class="reversefootnote" role="doc-backlink">↩</a>

[^martingale]: To conclude that the average of the noise term is zero, we also need it to be integrable, e.g., when the coefficients of the SDE and the costs are smooth and bounded. See <span id="cite-oksendal2003"></span>[Øksendal (2003)](#ref-oksendal2003) for weaker conditions.
