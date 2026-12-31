---
layout: post
title: "Generative Flow Networks"
date: 2026-03-14
last_updated: 2026-12-31
description: "Why soft RL oversamples objects with many construction orders, and how GFlowNets divide probability among paths."
post_type: tutorial
selected: true
authors: ["Sungsoo Ahn"]
order: 1
series: stochastic-generative-models
series_title: "Stochastic Processes and Generative Models"
series_description: "A reading path from stochastic dynamics to statistical mechanics, path measures, and generative modeling."
series_order: 4
categories: [generative-modeling]
tags: [generative-models, reinforcement-learning, variational-inference, sampling]
toc:
  sidebar: left
related_posts: false
---

<p style="color: #666; font-size: 0.9em; margin-bottom: 1.5em;">
<em>Note: This post introduces Generative Flow Networks (GFlowNets) for ML researchers who already think in terms of probability distributions and sampling. It follows the probabilistic view from a KAIST talk in June 2024 and starts from what soft RL can and cannot sample. For the original framing, see Emmanuel Bengio's <a href="https://youtu.be/H2w-TrAzrBA">Introduction to GFlowNets</a> and Yoshua Bengio's GFlowNet Tutorial.</em>
</p>

## Introduction

Suppose that we would like to sample a molecule $$x$$ with probability proportional to $$\exp R(x)$$, where $$R(x)$$ is a score that we can compute for any given molecule. Many sampling problems have this form. In statistical mechanics, $$R(x)$$ is the negative energy divided by the temperature, and we sample from the Boltzmann distribution. In Bayesian inference, $$R(x)$$ is the log-likelihood plus the log-prior, and we sample from the posterior.

We can construct a molecule step by step, e.g., by adding one atom at a time, and compute its score at the end. This looks like a reinforcement learning (RL) problem. In particular, soft RL adds an entropy term to the expected reward, and its optimal policy is a sampler rather than an optimizer. Does this already solve our problem?

It does when there is only one way to construct each object. However, we can usually construct the same molecule in many different orders. Soft RL samples construction orders rather than molecules, so it counts a molecule once for every order and generates molecules with many construction orders too often. **Generative Flow Networks** (GFlowNets, <span id="cite-bengio2021"></span>[Bengio et al., 2021](#ref-bengio2021)) are designed to sample correctly in this setting.

In this post, I will first describe the sampling problem and how soft RL solves it when each object has a single construction order. We will then see what goes wrong with multiple construction orders, and derive GFlowNets as a way to fix it.

## Part I: Why Not RL?

### The Target Distribution

Let us first state the sampling problem.

> **Target distribution.** The goal is to learn a policy $$p_\theta(x)$$ that approximates
>
> $$\begin{aligned}p^*(x)&=\frac{\exp R(x)}{Z},\\ Z&=\sum_{x\in\mathcal X}\exp R(x).\end{aligned}$$
>
> where $$R(x)$$ is the log reward (or negative energy), $$\mathcal{X}$$ is a finite set of objects, and $$Z$$ is the partition function — a normalizing constant that ensures the probabilities sum to one.
{: .block-definition }

A score such as a docking score can be negative, but its exponential is always positive. We write $$w(x)=\exp R(x)$$ and call it the weight of $$x$$. We sample each object with probability proportional to its weight.

In the molecule example, we can evaluate $$R(x)$$ for a given molecule $$x$$, e.g., by running a docking simulation. However, computing the normalization constant $$Z$$ requires summing over all possible molecules, which is intractable. Also, unlike the usual setting of training VAEs or diffusion models, we are only given access to the reward function and do not assume a dataset of samples from $$p^*(x)$$.

The standard way to sample from $$p^*(x)$$ without knowing $$Z$$ is Markov chain Monte Carlo (MCMC), e.g., Metropolis-Hastings. However, each run produces a single correlated chain of samples. When we need repeated samples from the same distribution, or from many related distributions, rerunning MCMC from scratch is wasteful.

Can we instead train a model once and then draw a fresh sample whenever we need one? This is called **amortized sampling**. For an object like a molecule, a natural model is a policy that constructs the object through a sequence of decisions. There is a price for this. Unlike an MCMC chain, the learned policy does not automatically preserve the target distribution. Its sampling accuracy depends on training, exploration, and model capacity.

### Soft RL as a Sampler

How do we train such a policy? It makes a sequence of decisions and receives a score at the end, which is exactly the setting of RL. So why not simply use RL with $$R(x)$$ as the reward?

Standard RL maximizes the expected reward. A policy that always generates the single object with the highest reward is already optimal. This solves an optimization problem, not our sampling problem.

Soft RL, also called maximum entropy RL, additionally rewards the policy for being random. Let $$\tau$$ denote a trajectory, i.e., the sequence of construction steps that ends at an object $$x$$, and let $$p(\tau)$$ be the probability that the policy follows it. Soft RL maximizes the expected reward plus the entropy of the trajectory,

$$
J(p)=\mathbb E_{\tau\sim p}\left[\note{indigo}{R(x)}{reward} \; \note{gray}{-\log p(\tau)}{entropy}\right].
$$

Since $$p(\tau)$$ is a product of the probabilities of the individual decisions, $$-\log p(\tau)$$ is a sum of one term per decision. This is the usual entropy bonus that soft RL adds at every step.

Which policy is optimal? To see this, we replace $$R(x)$$ by $$\log w(x)$$ and introduce the distribution $$q(\tau)$$ that assigns to each trajectory a probability proportional to the weight of its final object. With $$C=\sum_\tau w(x)$$ as its normalizing constant, we obtain

$$
\begin{aligned}
q(\tau)&=\frac{w(x)}{C},\\
J(p)&=\mathbb E_{\tau\sim p}\left[\log\frac{w(x)}{p(\tau)}\right]\\
&=\log C-\mathrm{KL}(p\,\|\,q).
\end{aligned}
$$

The KL divergence is zero when $$p=q$$ and positive otherwise. Hence, the optimal policy of soft RL samples each trajectory with probability proportional to $$w(x)$$ (see <span id="cite-levine2018"></span>[Levine, 2018](#ref-levine2018) for this view of RL). Entropy turns RL from an optimizer into a sampler.

Let us check this with a simple example. Suppose that we have three objects $$x_1$$, $$x_2$$, and $$x_3$$ with weights 4, 2, and 1, respectively. We can sample from the desired distribution by preparing seven tickets, four for $$x_1$$, two for $$x_2$$, and one for $$x_3$$, and sampling a ticket uniformly at random. Note that these numbers are the weights $$w(x)$$, not the log rewards. For example, $$R(x_1)=\log 4$$.

Now suppose that we can only construct an object by following the graph below. Starting from the initial state, we can move to either A or B. From A, we can generate $$x_1$$ or $$x_2$$, whereas from B, we can only generate $$x_3$$. With what probability should we move to A?

{% include figure.liquid loading="eager" path="assets/img/blog/gfn_tree.svg" alt="Seven strands leave the initial state. Six pass through A, four of them to x₁ and two to x₂. One passes through B to x₃." class="img-fluid mx-auto d-block" zoomable=true caption="Each strand is one ticket, and the numbers on the branches count them. Divide each count by the total leaving its node to get a forward probability. The columns on the right compare the tickets that arrive at each object with its weight." %}

Since six out of the seven tickets correspond to objects reachable through A, we should choose A with probability 6/7. Conditioned on choosing A, we should generate $$x_1$$ with probability 4/6. Hence, the marginal probability of generating $$x_1$$ is $$(6/7)(4/6)=4/7$$, as desired.

This is also the optimal policy of soft RL. There are three trajectories, one for each object, and soft RL samples them with probabilities proportional to 4, 2, and 1. When each object has a single trajectory, sampling a trajectory is the same as sampling an object, and soft RL solves our problem.

### Objects with Multiple Construction Orders

What happens if we add an edge from B to $$x_2$$? The target distribution over the three objects remains the same. However, there are now two ways of generating $$x_2$$, one through A and one through B. Soft RL assigns to each trajectory the full weight of its final object, so we now have four trajectories with weights 4, 2, 2, and 1.

{% include animation.liquid path="assets/img/blog/gfn_soft.webp" still="assets/img/blog/gfn_soft-still.webp" alt="The graph starts with seven strands. Two more strands grow from the initial state through B to x₂. The total rises from seven to nine, and four tickets arrive at x₂ instead of two." caption="What soft RL samples after we add the edge from B to x₂. The new route also carries the full weight of two tickets, so four tickets arrive at x₂ (in red) instead of two. The total grows from seven to nine." %}

The figure shows the consequence. The two tickets of $$x_2$$ are counted once on the route through A and once more on the route through B. The marginal probability of generating $$x_2$$ becomes $$4/9$$ instead of $$2/7$$, simply because there are two ways of generating it. The other two objects are now generated too rarely. Training longer does not help, since this is the optimum of the soft RL objective.

In general, let $$n(x)$$ be the number of trajectories that end at $$x$$. Each of them has probability proportional to $$w(x)$$, so soft RL generates $$x$$ with probability ([Bengio et al., 2021](#ref-bengio2021), Proposition 1)

$$
p(x)=\frac{\noteup{rose}{n(x)}{number of trajectories}\,w(x)}{\sum_{x'\in\mathcal X}n(x')\,w(x')}.
$$

How large can this effect be? Suppose that we construct a set by adding one element at a time and can stop at any size. There are $$3!=6$$ orders for a set of three elements and $$10!=3{,}628{,}800$$ orders for a set of ten. Even if the two sets have the same weight, soft RL generates the larger one about 600,000 times more often. In the same way, soft RL favors larger molecules simply because there are more ways to construct them.

If we knew $$n(x)$$, we could simply divide it out by using $$R(x)-\log n(x)$$ as the reward. For a set, $$n(x)$$ is a factorial. For a molecule, however, there is no such simple formula. Counting the orders requires going through the partial molecules that can appear on the way, and their number can grow exponentially with the size of the molecule. Can we correct the distribution without counting?

### Splitting the Weight

The error came from giving the full weight of $$x_2$$ to both of its trajectories. Instead, we can distribute the two tickets over the two trajectories, one for each trajectory.

{% include animation.liquid path="assets/img/blog/gfn_seven.webp" still="assets/img/blog/gfn_seven-still.webp" alt="The graph starts with nine strands. Each of the two routes to x₂ shrinks from two strands to one. The total returns to seven, and two tickets arrive at x₂." caption="We start from the nine tickets of soft RL and split the two tickets of x₂. Each route to x₂ now carries one ticket, the total is seven again, and every object receives as many tickets as its weight." %}

Now, five tickets correspond to A and two tickets correspond to B. Conditioned on A and B, the probabilities of generating the middle object are $$1/5$$ and $$1/2$$, respectively. Marginalizing over the two trajectories, we obtain

$$
p(x_2)=\frac57\frac15+\frac27\frac12=\frac27.
$$

Do we need to know the number of trajectories for this? No. Any split works as long as the shares add up to the two tickets of $$x_2$$. We will see that we can define such a split by a sequence of local decisions, without ever counting the trajectories.

This is the main idea behind GFlowNets. We would like to learn the local transition probabilities such that the resulting marginal distribution over the terminal objects coincides with the target distribution. Of course, in the molecule example, we cannot explicitly enumerate all possible molecules and assign tickets to them. How do we define the split and train the model in this case?

## Part II: GFlowNet Basics

### DAG of States

Before we can split the weight of a molecule, we need to describe the routes that lead to it. In the ticket example, the middle object had two of them. Does this happen when we build an actual molecule? Suppose we start with a benzene ring and attach two groups on opposite sides of the ring. At each step we choose either a hydroxyl group (–OH) or a methyl group (–CH₃). How many different molecules can we make?

{% include figure.liquid loading="eager" path="assets/img/blog/gflownet/fig_dag_molecules.svg" alt="Benzene branches to phenol or toluene. Both lead to p-cresol. Phenol can also give hydroquinone, and toluene can also give p-xylene." class="img-fluid mx-auto d-block" zoomable=true caption="The purple path adds –OH first and the teal path adds –CH₃ first. Both end at p-cresol. This example illustrates the construction process in <a href='https://jmlr.org/papers/v24/22-0364.html'>Bengio et al. (2023)</a>." %}

There are four sequences of choices but only three molecules. Look at p-cresol. Can we tell from its structure whether we went through phenol or toluene? The molecule keeps no record of which group we added first. If the three molecules had equal weights, soft RL would generate p-cresol with probability $$1/2$$ and each of the other two with probability $$1/4$$.

To split the weight of p-cresol, we therefore have to look at the construction process and not only at the final molecule. A GFlowNet represents this process as a **directed acyclic graph (DAG)**. Each node is a molecular structure and each arrow is an action that adds one group. The benzene ring itself contains a cycle, but the construction graph is acyclic because each step increases the number of groups on the ring.

- The **initial state** $$s_0$$ is the benzene ring.
- The **intermediate states** $$s_1$$ and $$s_2$$ are phenol and toluene.
- The **terminal states** $$x_1$$, $$x_2$$, and $$x_3$$ are the three completed molecules.

{% include figure.liquid loading="eager" path="assets/img/blog/gflownet/fig_dag_abstract.svg" alt="The two paths from s₀ through s₁ and s₂ merge at x₂, p-cresol." class="img-fluid mx-auto d-block" zoomable=true caption="Replace each structure by a state label and we recover the ticket example. Phenol and toluene play the roles of A and B. The two tickets for p-cresol belong to the same terminal state, x₂." %}

### Forward Policy

To generate a molecule, we start from $$s_0$$ and need a rule for choosing an arrow at each state. This rule is the forward policy $$p_\mathrm{F}(s_t \mid s_{t-1})$$, a neural network that looks at the current partial object and decides what to add next. A trajectory $$\tau = (s_0, s_1, \ldots, s_T = x)$$ is a complete path from the initial state to a terminal state. Its probability is the product of all transition probabilities along the path:

$$p_\mathrm{F}(\tau) = \prod_{t=1}^{T} p_\mathrm{F}(s_t \mid s_{t-1})$$

The probability of generating a specific object $$x$$ is the sum over all trajectories that end at $$x$$:

$$p_\mathrm{F}(x) = \sum_{\tau \in \mathcal{T}(x)} p_\mathrm{F}(\tau)$$

where $$\mathcal{T}(x)$$ is the set of all trajectories that terminate at $$x$$. For p-cresol, the two trajectories are $$s_0 \to s_1 \to x_2$$ through phenol and $$s_0 \to s_2 \to x_2$$ through toluene. In the ticket example each has probability $$1/7$$, so we sample p-cresol with probability $$2/7$$.

We can draw this calculation as a square of area one, where each of the seven tickets is a tile of area $$1/7$$. First, cut the square vertically by the first choice, into a column of width $$5/7$$ for $$s_1$$ and a column of width $$2/7$$ for $$s_2$$. Then cut each column horizontally by the second choice. The area of a piece is its width times its height, i.e., the product of the two probabilities along a path.

{% include figure.liquid loading="eager" path="assets/img/blog/gflownet/fig_forward_policy.svg" alt="Left: the graph with the two paths to x₂ in purple and teal and their forward probabilities. Right: a unit square cut into a wide column for s₁ and a narrow column for s₂. The lowest fifth of the first column and the lower half of the second column are colored, and each has area one seventh." class="img-fluid mx-auto d-block" zoomable=true caption="(a) Multiply the forward probabilities along each colored path. Pale arrows lead to other objects. (b) The same products as areas. The width of a column is the probability of the first choice, and the height of a piece is the probability of the second choice. The two colored tiles are the two paths to x₂." %}

The purple tile is wide and flat, since we often go to $$s_1$$ but rarely continue to $$x_2$$ from there. The teal tile is narrow and tall. Both have area $$1/7$$, and together they are the probability of $$x_2$$.

### The Key Difficulty

We would like to have $$p_\mathrm{F}(x) \approx p^*(x)$$ for every object $$x$$. However, even evaluating $$p_\mathrm{F}(x)$$ for a single object requires marginalizing over $$\mathcal{T}(x)$$. For example, consider how many different orders we could use to construct a molecule consisting of 20 atoms.

The key observation is that we do not have to evaluate this sum, since there is a sufficient condition for matching the two distributions. If we can construct a target distribution over trajectories whose marginal distribution over $$x$$ is $$p^*(x)$$, it suffices to match the probability of each individual trajectory. Summing both sides over the trajectories in $$\mathcal{T}(x)$$ then gives the desired equality for each object.

How do we construct such a target distribution over trajectories? Soft RL also matches a target over trajectories, but that target gives the full weight $$w(x)$$ to every trajectory, so its marginal is not $$p^*(x)$$. We have to split the weight instead.

### Backward Policy

To define a target distribution over trajectories, we need a way to decompose each terminal object $$x$$ into a trajectory. The backward policy $$p_\mathrm{B}(s_{t-1} \mid s_t)$$ does this: given a state, it assigns probabilities to its parent states in the DAG. In the ticket example, it decides how the two tickets of the middle object are divided between A and B. Starting from a terminal state $$x$$ and repeatedly sampling parents, we trace a path back to the initial state $$s_0$$ — a trajectory in reverse.

For example, consider a set of ten distinct elements assembled in any order. A backward policy can remove one element uniformly at each step. Each of the $$10!$$ possible histories then has probability $$1/10!$$. This is the correction by $$1/n(x)$$ from Part I, and we obtained it from ten local choices without counting the histories. For a general graph, the histories need not be equally likely. What matters is that their probabilities sum to one.

Does this always hold? Write $$p_\mathrm{B}(\tau\mid x)$$ for the product of backward transition probabilities. On a finite DAG with a unique source, every sequence of parent choices ends there. Consequently,

$$
\sum_{\tau\in\mathcal T(x)}p_\mathrm{B}(\tau\mid x)=1.
$$

We can therefore define a normalized target over paths by first drawing an object and then drawing its history,

$$
q_\mathrm{B}(\tau)=\note{gray}{\frac{w(x)}{Z}}{draw an object}\;\note{amber}{p_\mathrm{B}(\tau\mid x)}{draw its history}.
$$

Since the probabilities of the histories of each object sum to one, the marginal of this distribution over the objects is the target distribution, as required. In terms of the square, this means that we cut it in the opposite order. We first cut it horizontally into one row per object, and then cut each row vertically by its history. The figure shows this for p-cresol.

{% include figure.liquid loading="eager" path="assets/img/blog/gflownet/fig_backward_policy.svg" alt="Left: from x₂, arrows point left to either parent with probability one half, then to the initial state with probability one. Right: a unit square cut into rows of height four sevenths, one seventh, and two sevenths for x₁, x₃, and x₂. The row of x₂ is cut into two equal tiles of area one seventh." class="img-fluid mx-auto d-block" zoomable=true caption="(a) Start at x₂ on the right. A uniform backward policy chooses either parent with probability 1/2. Each parent has only one predecessor, so the next step is certain. (b) The height of a row is the probability of the object. The row of x₂ is cut into its two histories." %}

The row of $$x_2$$ has height $$2/7$$, and each of its two histories takes half of the width. This again gives two tiles of area $$2/7\times1/2=1/7$$. The backward policy can cut the row in any way, but it cannot change its height.

### Flows

We now have a target probability for every trajectory. How should the forward policy decide at each state in order to match it? In Part I, we answered this by following tickets through the graph. The backward policy lets us do the same for any graph. Each object $$x$$ starts with $$w(x)$$ tickets, and the backward policy sends the share $$p_\mathrm{B}(\tau\mid x)$$ of them along the trajectory $$\tau$$. We call the number of tickets on a trajectory its **backward flow**,

$$
f_\mathrm{B}(\tau)=w(x)\,p_\mathrm{B}(\tau\mid x).
$$

Let us compute it for the ticket example with the uniform backward policy. The states A and B of Part I are now $$s_1$$ and $$s_2$$, and we number the four trajectories $$\tau_1$$ to $$\tau_4$$ from top to bottom. The animation adds their flows one at a time.

{% include animation.liquid path="assets/img/blog/gfn_flows.webp" still="assets/img/blog/gfn_flows-still.webp" alt="Seven strands run from the three objects on the right to the initial state on the left. Four come from x₁, two from x₂ along different routes, and one from x₃." caption="Each strand is one ticket and each color is one trajectory. The number inside an object is its weight. The number inside any other state counts the tickets that have arrived so far." %}

First, the four tickets of $$x_1$$ travel to $$s_1$$ and then to $$s_0$$. Next, $$x_2$$ has two tickets. It sends one through $$s_1$$ and one through $$s_2$$, since the backward policy chooses either parent with probability $$1/2$$. Finally, the single ticket of $$x_3$$ travels through $$s_2$$. All seven tickets arrive at $$s_0$$, so the total flow is the partition function, $$Z=7$$.

Once all the tickets are in place, we can also count them at a state. Five strands pass through $$s_1$$, four from $$\tau_1$$ and one from $$\tau_2$$. This is the **state flow** $$f(s)$$, the sum of the flows of all trajectories that pass through $$s$$. In the same way, counting the strands on an edge gives the flow of the edge.

These counts give us the forward policy. Now read the picture from left to right. Of the five tickets at $$s_1$$, four go to $$x_1$$ and one goes to $$x_2$$, so we should move to $$x_1$$ with probability $$4/5$$ and to $$x_2$$ with probability $$1/5$$. If the forward policy divides the tickets in this way at every state, it generates each trajectory with probability equal to its share of the $$Z$$ tickets. In other words, the **forward flow** $$Z\,p_\mathrm{F}(\tau)$$ equals the backward flow for every trajectory,

$$
\note{purple}{Z\,p_\mathrm{F}(\tau)}{forward flow} = \note{amber}{f_\mathrm{B}(\tau)}{backward flow}.
$$

Dividing both sides by $$Z$$ gives $$p_\mathrm{F}(\tau)=q_\mathrm{B}(\tau)$$, which is the condition that we were looking for. In the square, the left side cuts by the first choice and the right side cuts by the object. The two distributions are equal if both cuts give every trajectory the same area:

{% include animation.liquid path="assets/img/blog/gfn_cuts.webp" still="assets/img/blog/gfn_cuts-still.webp" alt="Seven tiles of equal area form a unit square, first in three rows for the three objects and then in two columns for the two first choices. The tiles change their shape and position, but not their area." caption="The seven tickets, cut in two ways. The colors show the four trajectories, as in the animation above. First, we choose an object and then its history. Then, we make the first choice and then the second one. Every tile changes its shape but keeps its area of 1/7." %}

The backward policy fixes the areas in the first cut. The forward policy has to find the widths and heights of the second cut that reproduce them. For example, the first column has to hold the five purple tiles, so its width is $$5/7$$.

A GFlowNet learns to match the forward flow to the backward flow, hence the name Generative *Flow* Network.

### Changing the Split

We have used the uniform backward policy, but this was our choice. We could also send more tickets of $$x_2$$ through $$s_1$$ than through $$s_2$$. Does this change how often we generate $$x_2$$? In the animation below, we slide $$p_\mathrm{B}(s_1\mid x_2)$$ from one to zero and back.

{% include animation.liquid path="assets/img/blog/gfn_split.webp" still="assets/img/blog/gfn_split-still.webp" alt="As the backward probability slides from one to zero, the light purple route through s₁ becomes thinner and the light teal route through s₂ becomes thicker. The bars of these two trajectories change, but the bars of the three objects do not." caption="The slider sets how x₂ divides its two tickets. Line widths show the flows. The upper bars show the tickets on each trajectory, and the lower bars show the tickets of each object. The middle bar at the bottom stacks the two trajectories that end at x₂." %}

When the slider is at one, both tickets of $$x_2$$ travel through $$s_1$$, and we recover the first graph of Part I, where $$x_2$$ had a single route. As the slider moves to the left, the tickets move from the light purple route to the light teal route. For example, at $$0.75$$, the two routes carry 1.5 and 0.5 tickets. The forward policy has to follow. At this point, 5.5 of the seven tickets pass through $$s_1$$, so we move to $$s_1$$ with probability $$5.5/7$$ instead of $$5/7$$.

Now compare the two rows of bars. The bars of $$\tau_2$$ and $$\tau_3$$ change continuously, but one grows by exactly as much as the other shrinks. Their sum is always two, so the bar of $$x_2$$ does not move. **The distribution over construction histories changes, but the distribution over objects stays fixed.** The reward determines how many tickets an object has, and the backward policy only determines how they are divided over its trajectories. We can therefore fix the backward policy, e.g., to be uniform over the parents, or learn it jointly with the forward policy.

---

## Part III: Training Objectives

In the ticket example, we found the forward policy by counting the tickets on every edge. For molecules, we cannot do this, since we would have to go through all the objects. Can we instead check whether the two flows match on a single trajectory?

The backward flow is easy to compute. We evaluate the reward of the final object once and multiply the backward probabilities along the trajectory. For the forward flow, we multiply the forward probabilities, but we also need $$Z$$, the total number of tickets over all objects. This is the one quantity that we cannot compute. We therefore treat it as another unknown and learn it together with the policy. Let $$Z_\theta$$ be a trainable scalar that replaces $$Z$$ in the forward flow,

$$
\begin{aligned}
f_\mathrm{F}(\tau)&=Z_\theta\,p_\mathrm{F}(\tau),\\
f_\mathrm{B}(\tau)&=\exp R(x)\,p_\mathrm{B}(\tau\mid x).
\end{aligned}
$$

Both sides can now be evaluated for any given trajectory. Nothing forces $$Z_\theta$$ to be correct at the beginning of training. However, we will see that if the two flows match on every trajectory, $$Z_\theta$$ has to be equal to $$Z$$.

### Trajectory Balance (TB)

The trajectory balance objective (<span id="cite-malkin2022"></span>[Malkin et al., 2022](#ref-malkin2022)) directly enforces the equality $$f_\mathrm{F}(\tau) = f_\mathrm{B}(\tau)$$ for complete trajectories. If the equality holds, then $$\log(f_\mathrm{F} / f_\mathrm{B}) = 0$$. Squaring this log-ratio gives a loss that is zero when the flows match and positive otherwise:

> **Trajectory Balance.** For a trajectory $$\tau = (s_0, \ldots, s_T = x)$$:
>
> $$\mathcal L_\mathrm{TB}(\tau)=\left(\log\frac{\noteup{purple}{f_\mathrm{F}(\tau)}{forward flow}}{\note{amber}{f_\mathrm{B}(\tau)}{backward flow}}\right)^2$$
>
> The loss is zero when the forward flow $$Z_\theta \prod p_\mathrm{F}$$ equals the backward flow $$\exp R(x) \prod p_\mathrm{B}$$ for every trajectory.
{: .block-definition }

Let us see what this means in the ticket example. The figure shows all the quantities that enter the loss, each on the full graph.

{% include figure.liquid loading="eager" path="assets/img/blog/gflownet/fig_trajectory_balance.svg" alt="Four copies of the ticket graph. The top row shows the backward policy and the four backward flows 4, 1, 1, 1. The bottom row shows the forward policy and the same four forward flows." class="img-fluid mx-auto d-block" zoomable=true caption="Trajectory balance on the full graph. The top row starts from the objects and gives the backward flows. The bottom row starts from the root and gives the forward flows. The loss compares (b) and (d), one trajectory at a time. The purple edges in (a) and (c) belong to τ₂." %}

In the top row, we start from the weights inside the objects and multiply by the backward probabilities on the edges (a), which gives the backward flow of each trajectory (b). In the bottom row, we start from $$Z_\theta=7$$ inside the root and multiply by the forward probabilities (c), which gives the forward flow of each trajectory (d). TB asks whether (b) and (d) agree. For $$\tau_2$$, we follow the purple edges and obtain $$7(5/7)(1/5)=1$$ from the root and $$2(1/2)(1)=1$$ from the object, so its loss is zero.

What happens if the policy is wrong? Suppose that we move from $$s_0$$ to $$s_1$$ with probability $$6/7$$ instead of $$5/7$$. The forward flow of $$\tau_2$$ becomes $$7(6/7)(1/5)=6/5$$, while its backward flow is still one. The loss is $$(\log(6/5))^2$$, and training pushes the two flows back together.

Why is matching the trajectories enough? Suppose that the loss is zero on every trajectory. We sum the balance equations over the trajectories that end at the same object,

$$
\begin{aligned}
Z_\theta p_\mathrm{F}(x)
&=w(x)\sum_{\tau\in\mathcal T(x)}p_\mathrm{B}(\tau\mid x)\\
&=w(x).
\end{aligned}
$$

We then sum over the objects. The forward policy always ends at some object, so the left side becomes $$Z_\theta$$ and we obtain $$Z_\theta=\sum_x w(x)=Z$$. Hence, the trainable scalar has found the partition function, and each object is generated with probability $$w(x)/Z$$, as desired.

Note that the residual of a trajectory contains the first decision and the final reward at the same time. This can help credit assignment, but the benefit depends on trajectory length, exploration, and the competing objective; it is not a guarantee of easy optimization.

### Detailed Balance (DB)

TB applies to entire trajectories, which can be long. Can we impose a condition on a single transition instead? The detailed balance objective (<span id="cite-bengio2023"></span>[Bengio et al., 2023](#ref-bengio2023); <span id="cite-deleu2022"></span>[Deleu et al., 2022](#ref-deleu2022)) does this, one edge at a time. The idea comes from detailed balance in Markov chain theory: in a reversible chain at equilibrium, probability flux along each edge must be equal in both directions.

> **Detailed Balance.** Write $$u=s_{t-1}$$ and $$v=s_t$$ for the two ends of an edge.
>
> $$\mathcal L_\mathrm{DB}(u,v)=\left(\log\frac{\noteup{purple}{f_\theta(u)\,p_\mathrm{F}(v\mid u)}{forward flow}}{\note{amber}{f_\theta(v)\,p_\mathrm{B}(u\mid v)}{backward flow}}\right)^2$$
>
> where $$f_\theta(s)$$ is a learned state flow — the total flow through state $$s$$. At the terminal states, it is fixed by the reward, $$f_\theta(x) = \exp R(x)$$. At the initial state, it is trainable and plays the role of the partition function, $$f_\theta(s_0) = Z_\theta$$.
{: .block-definition }

The state flow is the quantity that we counted in the animation of the flows. There, we could simply count the strands that pass through a state. Here, the model has to learn this number.

{% include figure.liquid loading="eager" path="assets/img/blog/gflownet/fig_detailed_balance.svg" alt="Four copies of the ticket graph with the backward policy, the forward policy, the state flows 7, 5, 2, 4, 2, 1, and the single edge from s₁ to x₂." class="img-fluid mx-auto d-block" zoomable=true caption="Detailed balance on the full graph. DB combines the two policies in (a) and (b) with the state flows in (c). Each loss looks at a single edge (d). The purple arrow is the forward probability, and the amber arrow is the backward probability." %}

Panels (a) and (b) show the same two policies as before, and (c) shows the flow of every state. In (d), we pick the edge from $$s_1$$ to $$x_2$$ and ignore the rest of the graph. How many tickets travel along this edge? Seen from $$s_1$$, one fifth of its five tickets go to $$x_2$$, which gives $$5(1/5)=1$$. Seen from $$x_2$$, half of its two tickets came from $$s_1$$, which gives $$2(1/2)=1$$. DB asks whether the two answers agree. The same holds for the other five edges. For example, on the edge from $$s_1$$ to $$x_1$$, we have $$5(4/5)=4\cdot 1$$, since $$x_1$$ has no other parent.

Each transition now has its own loss, so we can train on a single edge without waiting for the complete trajectory. What do we lose? First, the model must learn the state flow $$f_\theta(s)$$, an additional neural network that estimates how much total flow passes through each intermediate state. Second, the reward appears only in the loss of the last edge. An earlier edge compares two outputs of the network, so the information about the reward has to travel backward, one edge at a time.

For example, suppose that the model believes $$Z_\theta=14$$ and $$f_\theta(s_1)=f_\theta(s_2)=7$$ and moves to $$s_1$$ with probability $$1/2$$. Both edges leaving the initial state have zero loss, since $$14(1/2)=7\cdot 1$$, even though the correct flows are 7, 5, and 2. Only the edges into the terminal objects reveal the mistake. In TB, by contrast, the first decision and the reward appear in the same residual.

### Sub-Trajectory Balance (SubTB)

TB enforces balance over the full trajectory (a global residual); DB enforces balance over single edges (local but requires learning state flows). Sub-trajectory balance (<span id="cite-madan2023"></span>[Madan et al., 2023](#ref-madan2023)) interpolates between the two by enforcing balance on sub-trajectories of arbitrary length $$\ell$$.

> **Sub-Trajectory Balance.** Let $$j=i+\ell$$. The forward and backward flows along the segment from $$s_i$$ to $$s_j$$ are
>
> $$\begin{aligned}F_{ij}&=f_\theta(s_i)\prod_{t=i+1}^{j}p_\mathrm{F}(s_t\mid s_{t-1}),\\ B_{ij}&=f_\theta(s_j)\prod_{t=i+1}^{j}p_\mathrm{B}(s_{t-1}\mid s_t).\end{aligned}$$
>
> $$\mathcal L_\mathrm{SubTB}(s_i,\ldots,s_j)=\left(\log\frac{\noteup{purple}{F_{ij}}{forward flow}}{\note{amber}{B_{ij}}{backward flow}}\right)^2.$$
>
> Here $$f_\theta(s)$$ is the learned state flow. Setting $$\ell = 1$$ recovers DB; setting $$i = 0$$, $$\ell = T$$, and using the boundary conditions $$f_\theta(s_0) = Z_\theta$$, $$f_\theta(x) = \exp R(x)$$ recovers TB.
{: .block-definition }

The figure shows all the segments of $$\tau_2$$ in the ticket example.

{% include figure.liquid loading="eager" path="assets/img/blog/gflownet/fig_subtrajectory_balance.svg" alt="Three copies of the ticket graph highlight the first edge, the second edge, and both edges of the path to x₂. A fourth panel lists the ten segments of a path with four edges." class="img-fluid mx-auto d-block" zoomable=true caption="Sub-trajectory balance for τ₂. In (a) to (c), we start from the state flow at the left end and multiply by the forward probabilities (purple), or start from the right end and multiply by the backward probabilities (amber). In (d), each bar is one segment of a longer path. Black bars are the segments used by DB and TB, and gray bars are the new ones." %}

Since $$\tau_2$$ has two edges, it has three segments. Each of the first two consists of a single edge, so we obtain the DB conditions $$7(5/7)=5\cdot 1$$ in (a) and $$5(1/5)=2(1/2)$$ in (b). The third segment is the complete trajectory in (c), and we obtain the TB condition $$7(5/7)(1/5)=2(1/2)(1)$$. Note that the state flow of $$s_1$$ no longer appears in (c). Only the two ends of a segment matter.

In such a short trajectory, there is nothing between DB and TB. In (d), we therefore consider a path with four edges. It has ten segments. Four of them are single edges, one is the complete path, and the remaining five have two or three edges. These are the conditions that SubTB adds.

We have seen that balancing every trajectory is enough to sample correctly. Is it also enough to balance every edge? If we multiply the detailed balance equations along a segment, every internal state flow appears on both sides and cancels. Only the two endpoint flows remain, which gives the condition on the segment. For a complete path, the endpoint flows are $$Z_\theta$$ and $$w(x)$$, and we obtain TB. Hence, satisfying detailed balance on every edge also guarantees that we sample each object with probability proportional to its weight.

In practice, SubTB sums losses over all sub-trajectories of all lengths within a sampled trajectory, optionally weighting shorter sub-trajectories more heavily. This interpolates between local credit assignment (DB) and global credit assignment (TB), and often trains more stably than either alone.

### Computable Losses, Difficult Exploration

We introduced these losses because we cannot go through all the objects to count the tickets. For a sampled trajectory, the TB residual is indeed computable without enumerating the terminal distribution or estimating its normalizer separately. We can compute its gradient by backpropagating through the log-probabilities on that trajectory, without a REINFORCE estimator.

Does the trajectory have to come from the current policy? In policy gradient methods, it does, unless we correct for the mismatch, since the objective is an expectation under the current policy. Here, the balance condition has to hold on every trajectory separately. In the ticket example, we have to balance each of the four paths, no matter how often we look at each of them. The distribution of the training trajectories only decides which paths we check more often. As long as every path has some chance of being checked, the loss vanishes for the same solution. Hence, we can train on replayed trajectories without reweighting them.

However, the fact that we can evaluate the loss on a given trajectory does not imply that we can easily minimize it. We need to jointly learn the forward policy, the normalization constant, and possibly the backward policy. In particular, we can achieve a small loss on all the trajectories in a replay buffer even when we have never visited a region with high target probability. This motivates the discussion on exploration below.

---

## Part IV: The Training Loop

### Off-Policy Training with Replay

Since we can train on trajectories from any source, we can store and reuse the ones we have already evaluated. This gives the following RL-style loop, which the animation runs on the ticket example.

{% include animation.liquid path="assets/img/blog/gfn_replay.webp" still="assets/img/blog/gfn_replay-still.webp" alt="A loop from the forward policy to a replay buffer, to a loss on a batch, and back to the policy. The buffer fills up with trajectories from three rounds, and the probabilities of the policy change after each round." caption="Off-policy training with a replay buffer. In each round, the policy generates two trajectories, and they join the ones from earlier rounds. Batches of up to three trajectories are drawn from the buffer to update the policy and the scalar \(Z_\theta\). The numbers come from an actual run with the TB loss. Each round makes 120 updates, and the animation shows only the last batch." loading="lazy" %}

Each round has three steps:

1. **Collect** trajectories $$\{\tau^{(b)}\}_{b=1}^{B_1}$$ using the current forward policy $$p_\mathrm{F}$$.
2. **Store** these trajectories in a replay buffer $$\mathcal{B}$$.
3. **Train** the forward policy on a batch $$\{\tau^{(b)}\}_{b=1}^{B_2}$$ sampled from the replay buffer, minimizing $$\mathcal{L}_\mathrm{TB}$$, $$\mathcal{L}_\mathrm{DB}$$, or $$\mathcal{L}_\mathrm{SubTB}$$.

Follow the numbers on the graph. In the first round, the policy generates $$\tau_4$$ and $$\tau_3$$, which both pass through $$s_2$$. It has not seen $$x_1$$ yet, so it moves toward $$s_2$$ and underestimates the partition function, $$Z_\theta=3.2$$. In the second round, it visits $$x_1$$ for the first time. The probability of moving to $$s_1$$ rises to 0.71, and $$Z_\theta$$ rises to 7.2. After the third round, all four trajectories are in the buffer, and the policy is close to the correct probabilities $$5/7$$, $$4/5$$, and $$1/2$$.

Now look at the last batch. It contains one trajectory from each round, so two of the three were generated by an earlier policy. This is why the algorithm is called **off-policy**. Note also that the buffer contains $$\tau_1$$ twice, just like $$\tau_3$$, although $$\tau_1$$ carries four times as many tickets. This is not a problem, since each trajectory only has to be balanced by itself. Replay matters because reward evaluation is often expensive, such as docking simulations that take seconds per molecule. Replaying past trajectories extracts more learning signal per reward evaluation.

In practice, most implementations mix on-policy samples (fresh trajectories from the current $$p_\mathrm{F}$$) with replayed trajectories. The on-policy samples ensure the model keeps exploring new regions of the DAG, while the replay buffer provides a stable training distribution and prevents the model from forgetting high-reward regions it discovered earlier.

### Exploration

Fresh trajectories from the current policy are not always enough to find new regions. A pure on-policy GFlowNet only visits states reachable under its current forward policy. Until the policy visits a high-reward region, it gets no direct training signal from trajectories ending there. This is the same exploration challenge that plagues RL.

Common strategies include $$\epsilon$$-greedy exploration, tempering the forward policy, and prioritized replay buffers. In $$\epsilon$$-greedy exploration, the sampler takes a uniformly random action with probability $$\epsilon$$ instead of sampling from $$p_\mathrm{F}$$. Tempering raises the policy temperature to flatten the distribution and encourage more random choices. Prioritized replay oversamples high-reward trajectories so the model gets more training signal from the best discoveries.

These strategies construct each candidate from scratch. If we have already found a good candidate, we can also look for better ones nearby. In our work on local search (<span id="cite-kim2024gflownet"></span>[Kim et al., 2024](#ref-kim2024gflownet)), we undo the last few steps of a candidate using the backward policy and rebuild it using the forward policy. Since the new candidate is again produced by a sequence of construction steps, we also obtain the trajectory that we need for training.

### Backward Policy Design

In Part II, we saw that changing the backward policy does not change the target distribution over objects. Why should we care about its choice? The argument assumes that the loss is zero on every path. In practice, we only train on the paths we have visited, and the backward policy decides how much of the weight of an object is assigned to those paths.

**Uniform** backward policy assigns equal probability to all parent states. This is the simplest option. However, when an object can be constructed in many different ways, most of its weight is assigned to paths that we may never visit.

**Learned** backward policies are trained jointly with the forward policy. The backward policy can then move the weight toward the paths that the forward policy actually takes, so that the two are easier to match. The downside is more parameters and potential instability from co-adaptation.

To see why it helps to move the weight, suppose that we have never visited $$\tau_3$$, the path through $$s_2$$ to the middle object. With a uniform backward policy, the three remaining paths carry 4, 1, and 1 units. The model can balance all of them with $$Z_\theta=6$$ and generate the middle object with probability $$1/6$$ instead of $$2/7$$. If we assign both tickets of the middle object to the path we have visited, the same procedure gives $$Z_\theta=7$$ and the correct probability $$2/7$$. This is the idea behind the **pessimistic backward policy** (<span id="cite-jang2024"></span>[Jang et al., 2024](#ref-jang2024)), which assigns more of the weight of each object to the observed trajectories.

### Evaluation

How do we know whether the training was successful? We asked for samples with probability proportional to $$\exp R(x)$$. When we can enumerate all the objects or have a trusted reference, we should therefore compare how often each object is generated with its target probability.

For larger problems, this comparison is often out of reach, and papers report the average reward of the top-$$k$$ generated samples and the number of distinct modes discovered. These numbers tell us whether the sampler has found the objects with high reward. Do they also tell us whether it samples from the target distribution? In our toy example, the soft RL policy finds the best object and covers all three objects, just like the correct sampler. Yet, it generates the middle object with probability $$4/9$$ instead of $$2/7$$. Neither number would reveal the problem that we started with.

## Part V: Connections to Existing Frameworks

So far, we have derived the training objectives of GFlowNets starting from the requirement that the probability of generating a terminal object should be proportional to $$\exp R(x)$$. In this section, we will see how we can arrive at similar objectives starting from maximum entropy RL, variational inference, and generative modeling on the space of trajectories. We will then look at recent methods for large language models that use the same loss, and ask how much of the GFlowNet framework is new.

### Maximum-Entropy RL

In Part I, soft RL failed because its target over trajectories counts an object once for every path. We could repair it with the reward $$R(x)-\log n(x)$$, but this requires counting the paths. Now that we have a backward policy, can we repair it without counting?

The backward policy lifts the target over objects into a target over complete trajectories:

$$q_\mathrm{B}(\tau) = \frac{\exp R(x)}{Z} \prod_{t=1}^{T} p_\mathrm{B}(s_{t-1} \mid s_t)$$

where $$\tau = (s_0, \ldots, s_T = x)$$. The forward policy should match this path distribution. We can now repeat the derivation of Part I with $$q_\mathrm{B}$$ in place of $$q$$. For a fixed backward policy, the forward policy solves a soft RL problem whose terminal reward is $$R(x)$$ and whose shaped reward at every step, including the last one, is

$$r(s_{t-1}, s_t) = \log p_\mathrm{B}(s_{t-1} \mid s_t).$$

In the ticket example with a uniform backward policy, each of the two paths to the middle object receives an additive correction of $$-\log 2$$, which halves its weight. Here, this is the same as $$-\log n(x_2)$$. In general, the correction $$\log p_\mathrm{B}(\tau\mid x)$$ can differ between the paths to the same object. It only matters that the shares $$p_\mathrm{B}(\tau\mid x)$$ sum to one. Tiapkin et al. make this entropy-regularized RL equivalence explicit (<span id="cite-tiapkin2024"></span>[Tiapkin et al., 2024](#ref-tiapkin2024)), and Deleu et al. develop the same control view for multi-path discrete inference (<span id="cite-deleu2024control"></span>[Deleu et al., 2024](#ref-deleu2024control)).

In this sense, a GFlowNet is soft RL with a corrected reward. Note that this equivalence assumes a fixed backward policy. With learned $$p_\mathrm{B}$$, the shaped reward changes during training.

### Variational Inference

Matching $$p_\mathrm{F}(\tau)$$ to a target known up to its normalization constant is a familiar problem in variational inference, where we usually minimize a KL divergence. How is this related to trajectory balance? Let us first rewrite the TB residual as follows.

$$
\begin{aligned}
\Delta(\tau)&=\log Z_\theta+a(\tau),\\
a(\tau)&=\log p_\mathrm{F}(\tau)-R(x)\\
&\quad-\log p_\mathrm{B}(\tau\mid x).
\end{aligned}
$$

The KL divergence between the forward policy and the target over trajectories is the average of the same quantity, up to a constant:

$$
\mathrm{KL}(p_\mathrm{F}\,\|\,q_\mathrm{B})=\mathbb E_{\tau\sim p_\mathrm{F}}[a(\tau)]+\log Z.
$$

If we sample the trajectories from the current forward policy and fix the backward policy, the expected gradient of the TB loss with respect to the forward policy is exactly twice the gradient of this KL divergence (<span id="cite-malkin2023vi"></span>[Malkin et al., 2023](#ref-malkin2023vi)). In this case, TB is variational inference over trajectories. The two objectives differ once we train on trajectories from another source, such as a replay buffer.

In the KL divergence, the partition function only appears in an additive constant, so we can minimize it without knowing the partition function. Can we also avoid learning $$Z_\theta$$ in the squared loss? If the policies are balanced, $$-a(\tau)$$ equals $$\log Z$$ on every path. Hence, it suffices to check that $$a(\tau)$$ does not vary from one path to the next. To derive the corresponding loss, hold the policies and the trajectory sampling distribution $$W$$ fixed. The expected squared residual is

$$
\operatorname{Var}_W[a]+(\mathbb E_W[a]+\log Z_\theta)^2.
$$

Minimizing over the scalar $$\log Z_\theta$$ removes the second term. The first term gives us the *log-variance* objective, also known as VarGrad (<span id="cite-richter2020"></span>[Richter et al., 2020](#ref-richter2020)).

$$\mathcal L_\mathrm{LV}=\operatorname{Var}_{\tau\sim W}[a(\tau)].$$

Here $$W$$ is the trajectory sampling distribution used to estimate the loss. When $$W$$ is the current forward policy, the gradient with respect to the forward policy again agrees with that of the KL divergence, up to the factor of two. Note that this agreement concerns the forward policy only and does not automatically apply to a trainable backward policy. For other choices of the divergence between the two distributions over trajectories, see <span id="cite-zimmermann2022"></span>[Zimmermann et al. (2022)](#ref-zimmermann2022).

### Continuous-Time Generative Models

So far, we have constructed an object using a few discrete choices. A diffusion model also constructs a sample step by step, using many small Gaussian steps. Can we train such a sampler with the same objective?

For a finite number of steps, nothing changes. The ratio $$p_\mathrm{F}(\tau)/q_\mathrm{B}(\tau)$$ is a product over the steps, and its logarithm is $$a(\tau)+\log Z$$. The constant does not affect the variance, so the log-variance loss compares $$p_\mathrm{F}$$ and $$q_\mathrm{B}$$ directly. As the steps become smaller, the probability of each individual path vanishes, but the ratio has a limit under suitable conditions. This limit is called the *Radon-Nikodym derivative* $$dP/dQ$$, where $$P$$ and $$Q$$ are the continuous-time counterparts of $$p_\mathrm{F}$$ and $$q_\mathrm{B}$$. We discuss such ratios in the post on [Jarzynski's equality and diffusion models](/blog/2026/path-measures-generative-models/). The log-variance loss becomes

$$\mathcal{L}_\mathrm{LV}(P, Q) = \operatorname{Var}_{\tau \sim W}\left[\log \frac{dP}{dQ}(\tau)\right],$$

which still asks whether the log-ratio takes the same value on every path. Richter and Berner introduced this log-variance objective for learned diffusion samplers from unnormalized densities (<span id="cite-richter2024"></span>[Richter and Berner, 2024](#ref-richter2024)). Berner et al. later made the discrete-to-continuous connection explicit, showing how GFlowNet objectives converge to their continuous-time counterparts as the steps become smaller (<span id="cite-berner2026"></span>[Berner et al., 2026](#ref-berner2026)).

This connection lets us use ideas from one side on the other. For example, diffusion samplers can be trained with sub-trajectory objectives and replay buffers (<span id="cite-zhang2024dgfs"></span>[Zhang et al., 2024](#ref-zhang2024dgfs); <span id="cite-sendera2024"></span>[Sendera et al., 2024](#ref-sendera2024)). Adjoint Matching and Adjoint Sampling consider the same problem of sampling in proportion to a reward but formulate it as controlling the drift of a diffusion process (<span id="cite-domingo2025"></span>[Domingo i Enrich et al., 2025](#ref-domingo2025); <span id="cite-havens2025"></span>[Havens et al., 2025](#ref-havens2025)).

### Post-Training of Large Language Models

The same loss has recently appeared in the post-training of large language models (LLMs), mostly under other names. To see this, let us write post-training as a sampling problem.

Given a prompt $$c$$, an LLM generates a response $$x$$ one token at a time, and we receive a reward $$r(c,x)$$. We would like to increase the reward without moving too far from a reference policy $$p_\mathrm{ref}$$, e.g., the model before the update. A standard objective is the expected reward minus $$\beta$$ times the KL divergence from the reference policy. We can repeat the derivation for soft RL in Part I, which shows that the optimal policy is

$$
p^*(x\mid c)=\frac{1}{Z(c)}\,\note{gray}{p_\mathrm{ref}(x\mid c)}{reference policy}\,\note{indigo}{\exp\frac{r(c,x)}{\beta}}{reward}.
$$

This is our target distribution with the log reward $$R(x)=\log p_\mathrm{ref}(x\mid c)+r(c,x)/\beta$$. How many ways are there to construct a response? Tokens are only added at the end, so there is exactly one. The graph is a tree, the backward policy is one everywhere, and we do not have to split any weight. This is the case in which soft RL already samples correctly.

What remains is the loss. We take the TB residual for this target, multiply it by $$-\beta$$, and collect the terms that we can compute into

$$
u(x)=r(c,x)-\beta\log\frac{p_\theta(x\mid c)}{p_\mathrm{ref}(x\mid c)}.
$$

The TB loss becomes $$(u(x)-V(c))^2$$ with $$V(c)=\beta\log Z(c)$$, up to a constant factor. In other words, $$u(x)$$ has to take the same value for every response to the same prompt. The unknown $$V(c)$$ is again the partition function, and now there is one for every prompt. How do we handle it? Suppose that we have sampled the responses $$x_1,\ldots,x_k$$ to the prompt $$c$$, and let a bar denote the average over them. Several recent methods differ mainly in what they subtract from $$u$$:

$$
\begin{aligned}
\text{DRO:}\quad&\big(u(x_i)-V_\phi(c)\big)^2\\
\text{REBEL:}\quad&\big(u(x_1)-u(x_2)\big)^2\\
\text{Kimi K1.5, K2:}\quad&\big(u(x_i)-\bar r\big)^2\\
\text{GVPO:}\quad&\big(u(x_i)-\bar u\big)^2
\end{aligned}
$$

Direct Reward Optimization (DRO, <span id="cite-richemond2024"></span>[Richemond et al., 2024](#ref-richemond2024)) learns $$V_\phi(c)$$ with a second network, just as TB learns $$Z_\theta$$. REBEL (<span id="cite-gao2024"></span>[Gao et al., 2024](#ref-gao2024)) compares two responses to the same prompt, so that $$V(c)$$ cancels. Kimi K1.5 (<span id="cite-kimi2025a"></span>[Kimi Team, 2025a](#ref-kimi2025a)) starts from the loss with $$V(c)$$ and replaces it by the average reward $$\bar r$$, which is a good approximation when $$\beta$$ is large. Kimi K2 (<span id="cite-kimi2025b"></span>[Kimi Team, 2025b](#ref-kimi2025b)) builds on the same objective. Finally, GVPO (<span id="cite-zhang2025gvpo"></span>[Zhang et al., 2025](#ref-zhang2025gvpo)) subtracts the average of $$u$$ itself. Averaged over the responses, its loss is the variance of $$u$$, i.e., the log-variance objective that we have just seen. REBEL is closely related, since the squared difference between two independent samples from the same distribution is, on average, twice the variance.

These papers derive their losses from RL with a KL penalty rather than from GFlowNets. The connection was pointed out from the GFlowNet side. <span id="cite-bartoldson2025"></span>[Bartoldson et al. (2025)](#ref-bartoldson2025) train LLMs with the log-variance form of TB and note that the Kimi objective is nearly the same. <span id="cite-fawkes2026"></span>[Fawkes and Hartford (2026)](#ref-fawkes2026) generalize the squared loss to a family of losses, one for each $$f$$-divergence, and recover the Kimi loss from the reverse KL divergence. All of these losses can be trained on responses from an earlier policy, for the same reason that we could use a replay buffer in Part IV.

### Are GFlowNets a New Idea?

If several groups arrived at the same loss without GFlowNets, one may ask whether GFlowNets themselves are a new name for existing ideas. There are good arguments for this.

The closest predecessor is path consistency learning (PCL, <span id="cite-nachum2017"></span>[Nachum et al., 2017](#ref-nachum2017)), which appeared four years before the first GFlowNet paper. PCL trains a soft RL policy together with a value function. It minimizes a squared consistency error on sub-trajectories, and it uses both fresh trajectories and a replay buffer. This should sound familiar. [Deleu et al. (2024)](#ref-deleu2024control) prove that, with the reward correction $$\log p_\mathrm{B}$$ from above, the PCL and SubTB losses are equal up to a constant factor. The value function of PCL plays the role of our log state flow. Similarly, [Tiapkin et al. (2024)](#ref-tiapkin2024) relate DB to a variant of soft Q-learning.

The same happens with a reference policy. Relative trajectory balance (<span id="cite-venkatraman2024"></span>[Venkatraman et al., 2024](#ref-venkatraman2024)) was proposed for fine-tuning generative models as an alternative to RL with a KL penalty. <span id="cite-deleu2025"></span>[Deleu et al. (2025)](#ref-deleu2025) show that it is equivalent to Trust-PCL (<span id="cite-nachum2018"></span>[Nachum et al., 2018](#ref-nachum2018)), an extension of PCL with such a penalty. Finally, the log-variance objective was already known in variational inference.

What is left, then? The part that soft RL did not have is the one that we started with, i.e., the correction for objects with multiple construction orders. Even this can be written as a change of the reward, and it disappears for LLMs, where each response has a single construction order. In my view, this does not make GFlowNets less exciting. To me, the most exciting part is the goal of sampling with probability proportional to $$\exp R(x)$$, and GFlowNets brought back probabilistic methods and RL for this goal.

---

## FAQ

**Does GFlowNet work better than RL?**

It depends on the problem. If we only need the object with the highest reward, standard RL optimizes for this directly. If we need samples from $$p^*(x)$$ and each object has a single construction order, soft RL already targets the right distribution. In this case, the backward policy has nothing to decide, and the two problems coincide. The difference appears when an object has multiple construction orders.

**Do we really need energy-based sampling? Why not RL with diversity regularization?**
It depends on whether you need the *correct* distribution or merely a diverse set. If you need samples from the Boltzmann distribution, for example to compute expectations in statistical mechanics or Bayesian posterior inference, diversity regularization does not give the right answer. It produces a heuristically diverse set with no guarantees about relative probabilities. If diversity is a soft goal rather than a distributional requirement, adding diversity bonuses to RL is simpler.

**Isn't GFlowNet just variational inference?**
In my view, mostly yes. As we saw in Part V, TB with a fixed backward policy has the same expected gradient for the forward policy as the KL divergence over trajectories, up to a factor of two, when we train on samples from the current policy. Two features make this work well for constructing objects. First, the DAG gives a natural factorization of the variational distribution over trajectories, and the backward policy handles multiple construction orders. Second, the squared log-ratio loss allows off-policy training, so we can reuse past trajectories. The second feature is not unique to GFlowNets, since path consistency learning already trained with a squared loss and a replay buffer. I see the main contribution in the problem formulation, i.e., using RL-style interactive training to sample from energy-based distributions over structured objects, more than in the specific algorithm.

---

## Conclusion

In this post, we considered the problem of amortized sampling from an energy-based distribution over combinatorial objects given access to the energy function. Soft RL solves this problem when each object has a single construction order. With multiple orders, it samples each trajectory in proportion to the full weight of its object and generates an object too often when it has many of them. GFlowNets instead split the weight of each object over its trajectories. By introducing a backward policy to define the split, we obtained regression objectives that we can evaluate on individual trajectories. Once trained, we can repeatedly sample from the learned forward policy.

Coming back to the molecule example, note that we have only discussed how to sample from the distribution specified by the reward function. How well the reward function, e.g., a docking score, reflects the property we care about is a separate question, and even a perfect sampler would leave it open.

---

## References

- <span id="ref-bengio2021"></span>E. Bengio, M. Jain, M. Korablyov, D. Precup, and Y. Bengio, "Flow network based generative models for non-iterative diverse candidate generation," *NeurIPS*, 2021. [NeurIPS](https://proceedings.neurips.cc/paper/2021/hash/e614f646836aaed9f89ce58e837e2310-Abstract.html). <a href="#cite-bengio2021" class="reversefootnote" role="doc-backlink">↩</a>
- <span id="ref-levine2018"></span>S. Levine, "Reinforcement Learning and Control as Probabilistic Inference: Tutorial and Review," 2018. [arXiv](https://arxiv.org/abs/1805.00909). <a href="#cite-levine2018" class="reversefootnote" role="doc-backlink">↩</a>
- <span id="ref-malkin2022"></span>N. Malkin, M. Jain, E. Bengio, C. Sun, and Y. Bengio, "Trajectory balance: Improved credit assignment in GFlowNets," *NeurIPS*, 2022. [NeurIPS](https://proceedings.neurips.cc/paper_files/paper/2022/hash/27b51baca8377a0cf109f6ecc15a0f70-Abstract-Conference.html). <a href="#cite-malkin2022" class="reversefootnote" role="doc-backlink">↩</a>
- <span id="ref-bengio2023"></span>Y. Bengio, S. Lahlou, T. Deleu, E. J. Hu, M. Tiwari, and E. Bengio, "GFlowNet Foundations," *JMLR*, 2023. [JMLR](https://jmlr.org/papers/v24/22-0364.html). <a href="#cite-bengio2023" class="reversefootnote" role="doc-backlink">↩</a>
- <span id="ref-deleu2022"></span>T. Deleu, A. Góis, C. Emezue, M. Rankawat, S. Lacoste-Julien, S. Bauer, and Y. Bengio, "Bayesian structure learning with generative flow networks," *UAI*, 2022. [PMLR](https://proceedings.mlr.press/v180/deleu22a.html). <a href="#cite-deleu2022" class="reversefootnote" role="doc-backlink">↩</a>
- <span id="ref-madan2023"></span>K. Madan, J. Rector-Brooks, M. Korablyov, E. Bengio, M. Jain, A. Nica, T. Bosc, Y. Bengio, and N. Malkin, "Learning GFlowNets from partial episodes for improved convergence and stability," *ICML*, 2023. [PMLR](https://proceedings.mlr.press/v202/madan23a.html). <a href="#cite-madan2023" class="reversefootnote" role="doc-backlink">↩</a>
- <span id="ref-kim2024gflownet"></span>M. Kim, T. Yun, E. Bengio, D. Zhang, Y. Bengio, S. Ahn, and J. Park, "Local Search GFlowNets," *ICLR*, 2024. [OpenReview](https://openreview.net/forum?id=6cFcw1RxGr). <a href="#cite-kim2024gflownet" class="reversefootnote" role="doc-backlink">↩</a>
- <span id="ref-malkin2023vi"></span>N. Malkin, S. Lahlou, T. Deleu, X. Ji, E. Hu, K. Everett, D. Zhang, and Y. Bengio, "GFlowNets and variational inference," *ICLR*, 2023. [arXiv](https://arxiv.org/abs/2210.00580). <a href="#cite-malkin2023vi" class="reversefootnote" role="doc-backlink">↩</a>
- <span id="ref-zimmermann2022"></span>H. Zimmermann, F. Lindsten, J.-W. van de Meent, and C. A. Naesseth, "A Variational Perspective on Generative Flow Networks," 2022. [arXiv](https://arxiv.org/abs/2210.07992). <a href="#cite-zimmermann2022" class="reversefootnote" role="doc-backlink">↩</a>
- <span id="ref-tiapkin2024"></span>D. Tiapkin, N. Morozov, A. Naumov, and D. P. Vetrov, "Generative Flow Networks as Entropy-Regularized RL," *AISTATS*, 2024. [PMLR](https://proceedings.mlr.press/v238/tiapkin24a.html). <a href="#cite-tiapkin2024" class="reversefootnote" role="doc-backlink">↩</a>
- <span id="ref-deleu2024control"></span>T. Deleu, P. Nouri, N. Malkin, D. Precup, and Y. Bengio, "Discrete Probabilistic Inference as Control in Multi-path Environments," *UAI*, 2024. [PMLR](https://proceedings.mlr.press/v244/deleu24a.html). <a href="#cite-deleu2024control" class="reversefootnote" role="doc-backlink">↩</a>
- <span id="ref-richter2024"></span>L. Richter and J. Berner, "Improved sampling via learned diffusions," *ICLR*, 2024. [arXiv](https://arxiv.org/abs/2307.01198). <a href="#cite-richter2024" class="reversefootnote" role="doc-backlink">↩</a>
- <span id="ref-zhang2024dgfs"></span>D. Zhang, R. T. Q. Chen, C.-H. Liu, A. Courville, and Y. Bengio, "Diffusion Generative Flow Samplers: Improving learning signals through partial trajectory optimization," *ICLR*, 2024. [arXiv](https://arxiv.org/abs/2310.02679). <a href="#cite-zhang2024dgfs" class="reversefootnote" role="doc-backlink">↩</a>
- <span id="ref-sendera2024"></span>M. Sendera, M. Kim, S. Mittal, P. Lemos, L. Scimeca, J. Rector-Brooks, A. Adam, Y. Bengio, and N. Malkin, "Improved off-policy training of diffusion samplers," *NeurIPS*, 2024. [arXiv](https://arxiv.org/abs/2402.05098). <a href="#cite-sendera2024" class="reversefootnote" role="doc-backlink">↩</a>
- <span id="ref-domingo2025"></span>C. Domingo i Enrich, M. Drozdzal, B. Karrer, and R. T. Q. Chen, "Adjoint Matching: Fine-tuning Flow and Diffusion Generative Models with Memoryless Stochastic Optimal Control," *ICLR*, 2025. [ICLR](https://proceedings.iclr.cc/paper_files/paper/2025/hash/852f50969a9e523ec41d26f2f68bd456-Abstract-Conference.html). <a href="#cite-domingo2025" class="reversefootnote" role="doc-backlink">↩</a>
- <span id="ref-havens2025"></span>A. J. Havens, B. K. Miller, B. Yan, C. Domingo-Enrich, A. Sriram, B. Wood, D. Levine, B. Hu, B. Amos, B. Karrer, X. Fu, G.-H. Liu, and R. T. Q. Chen, "Adjoint Sampling: Highly Scalable Diffusion Samplers via Adjoint Matching," 2025. [arXiv](https://arxiv.org/abs/2504.11713). <a href="#cite-havens2025" class="reversefootnote" role="doc-backlink">↩</a>
- <span id="ref-berner2026"></span>J. Berner, L. Richter, M. Sendera, J. Rector-Brooks, and N. Malkin, "From discrete-time policies to continuous-time diffusion samplers: Asymptotic equivalences and faster training," *TMLR*, 2026. [arXiv](https://arxiv.org/abs/2501.06148). <a href="#cite-berner2026" class="reversefootnote" role="doc-backlink">↩</a>
- <span id="ref-richter2020"></span>L. Richter, A. Boustati, N. Nüsken, F. J. R. Ruiz, and Ö. D. Akyildiz, "VarGrad: A Low-Variance Gradient Estimator for Variational Inference," *NeurIPS*, 2020. [arXiv](https://arxiv.org/abs/2010.10436). <a href="#cite-richter2020" class="reversefootnote" role="doc-backlink">↩</a>
- <span id="ref-richemond2024"></span>P. H. Richemond, Y. Tang, D. Guo, D. Calandriello, M. G. Azar, R. Rafailov, B. Avila Pires, et al., "Offline Regularised Reinforcement Learning for Large Language Models Alignment," 2024. [arXiv](https://arxiv.org/abs/2405.19107). <a href="#cite-richemond2024" class="reversefootnote" role="doc-backlink">↩</a>
- <span id="ref-gao2024"></span>Z. Gao, J. D. Chang, W. Zhan, O. Oertell, G. Swamy, K. Brantley, T. Joachims, J. A. Bagnell, J. D. Lee, and W. Sun, "REBEL: Reinforcement Learning via Regressing Relative Rewards," 2024. [arXiv](https://arxiv.org/abs/2404.16767). <a href="#cite-gao2024" class="reversefootnote" role="doc-backlink">↩</a>
- <span id="ref-kimi2025a"></span>Kimi Team, "Kimi k1.5: Scaling Reinforcement Learning with LLMs," 2025. [arXiv](https://arxiv.org/abs/2501.12599). <a href="#cite-kimi2025a" class="reversefootnote" role="doc-backlink">↩</a>
- <span id="ref-kimi2025b"></span>Kimi Team, "Kimi K2: Open Agentic Intelligence," 2025. [arXiv](https://arxiv.org/abs/2507.20534). <a href="#cite-kimi2025b" class="reversefootnote" role="doc-backlink">↩</a>
- <span id="ref-zhang2025gvpo"></span>K. Zhang, Y. Hong, J. Bao, H. Jiang, Y. Song, D. Hong, and H. Xiong, "GVPO: Group Variance Policy Optimization for Large Language Model Post-Training," *NeurIPS*, 2025. [arXiv](https://arxiv.org/abs/2504.19599). <a href="#cite-zhang2025gvpo" class="reversefootnote" role="doc-backlink">↩</a>
- <span id="ref-bartoldson2025"></span>B. Bartoldson, S. Venkatraman, J. Diffenderfer, M. Jain, T. Ben-Nun, S. Lee, M. Kim, J. Obando-Ceron, Y. Bengio, and B. Kailkhura, "Trajectory Balance with Asynchrony: Decoupling Exploration and Learning for Fast, Scalable LLM Post-Training," *NeurIPS*, 2025. [arXiv](https://arxiv.org/abs/2503.18929). <a href="#cite-bartoldson2025" class="reversefootnote" role="doc-backlink">↩</a>
- <span id="ref-fawkes2026"></span>J. Fawkes and J. Hartford, "f-Trajectory Balance: A Loss Family for Tuning GFlowNets, Generative Models, and LLMs with Off- and On-Policy Data," *ICML*, 2026. [arXiv](https://arxiv.org/abs/2605.15417). <a href="#cite-fawkes2026" class="reversefootnote" role="doc-backlink">↩</a>
- <span id="ref-nachum2017"></span>O. Nachum, M. Norouzi, K. Xu, and D. Schuurmans, "Bridging the Gap Between Value and Policy Based Reinforcement Learning," *NeurIPS*, 2017. [arXiv](https://arxiv.org/abs/1702.08892). <a href="#cite-nachum2017" class="reversefootnote" role="doc-backlink">↩</a>
- <span id="ref-nachum2018"></span>O. Nachum, M. Norouzi, K. Xu, and D. Schuurmans, "Trust-PCL: An Off-Policy Trust Region Method for Continuous Control," *ICLR*, 2018. [arXiv](https://arxiv.org/abs/1707.01891). <a href="#cite-nachum2018" class="reversefootnote" role="doc-backlink">↩</a>
- <span id="ref-venkatraman2024"></span>S. Venkatraman, M. Jain, L. Scimeca, M. Kim, M. Sendera, M. Hasan, L. Rowe, et al., "Amortizing Intractable Inference in Diffusion Models for Vision, Language, and Control," *NeurIPS*, 2024. [arXiv](https://arxiv.org/abs/2405.20971). <a href="#cite-venkatraman2024" class="reversefootnote" role="doc-backlink">↩</a>
- <span id="ref-deleu2025"></span>T. Deleu, P. Nouri, Y. Bengio, and D. Precup, "Relative Trajectory Balance is equivalent to Trust-PCL," 2025. [arXiv](https://arxiv.org/abs/2509.01632). <a href="#cite-deleu2025" class="reversefootnote" role="doc-backlink">↩</a>
- <span id="ref-jang2024"></span>H. Jang, Y. Jang, M. Kim, J. Park, and S. Ahn, "Pessimistic Backward Policy for GFlowNets," *NeurIPS*, 2024. [Paper](https://arxiv.org/abs/2405.16012). <a href="#cite-jang2024" class="reversefootnote" role="doc-backlink">↩</a>
