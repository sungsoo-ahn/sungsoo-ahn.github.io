---
layout: post
title: "Generative Flow Networks"
date: 2026-03-14
last_updated: 2026-12-31
description: "Why two ways to build the same object can bias a sampler, and how GFlowNets divide probability among paths."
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
<em>Note: This post introduces Generative Flow Networks (GFlowNets) for ML researchers who already think in terms of probability distributions and sampling. It follows the probabilistic view from a KAIST talk in June 2024 and uses RL mainly as notation for sequential construction. For the original framing, see Emmanuel Bengio's <a href="https://youtu.be/H2w-TrAzrBA">Introduction to GFlowNets</a> and Yoshua Bengio's GFlowNet Tutorial.</em>
</p>

## Introduction

Suppose that we would like to generate a molecule that binds to a target protein. Given a reward function $$R(x)$$ that quantifies how well a molecule $$x$$ binds to the protein, a natural approach would be to train a policy that maximizes the expected reward using reinforcement learning (RL).

One issue with this formulation is that a policy generating a single molecule with the highest reward is already optimal. In practice, the reward function we use is often a proxy for the property we are interested in. Even if we could find the global optimum of this reward function, the corresponding molecule may perform poorly in an experiment. Hence, we would like to generate a diverse set of high-reward candidates for experimental validation.

How can we formulate this problem? One approach is to assign a positive weight to each molecule based on its reward and sample molecules with probabilities proportional to their weights.

## Sampling objects with multiple construction orders

In many applications, we construct an object sequentially, e.g., by adding one atom at a time to a molecule. An interesting issue arises when there are multiple ways of constructing the same object. Let us consider a simple example.

Suppose that we have three objects $$x_1$$, $$x_2$$, and $$x_3$$ with weights 4, 2, and 1, respectively. We can sample from the desired distribution by preparing seven tickets, four for $$x_1$$, two for $$x_2$$, and one for $$x_3$$, and sampling a ticket uniformly at random.

Now suppose that we can only sample an object by following the graph below. Starting from the initial state, we can move to either A or B. From A, we can generate $$x_1$$ or $$x_2$$, whereas from B, we can only generate $$x_3$$. With what probability should we move to A?

{% include figure.liquid loading="eager" path="assets/img/blog/gfn_tree.svg" alt="Six tickets pass through A and one passes through B." class="img-fluid mx-auto d-block" zoomable=true caption="Each ticket has only one route to its destination. The numbers on the branches count tickets. Divide each count by the total leaving its node to get a forward probability." %}

Since six out of the seven tickets correspond to objects reachable through A, we should choose A with probability 6/7. Conditioned on choosing A, we should generate $$x_1$$ with probability 4/6. Hence, the marginal probability of generating $$x_1$$ is $$(6/7)(4/6)=4/7$$, as desired.

What happens if we add an edge from B to $$x_2$$? The target distribution over the three objects remains the same. However, if we assign to each trajectory the weight of its terminal object, we now have four trajectories with weights 4, 2, 2, and 1. Consequently, the marginal probability of generating $$x_2$$ becomes $$4/9$$ instead of $$2/7$$, simply because there are two ways of generating it.

{% include figure.liquid loading="eager" path="assets/img/blog/gfn_seven.svg" alt="Seven units split into five at A and two at B. Each sends one unit to the middle object." class="img-fluid mx-auto d-block" zoomable=true caption="Read from left to right. Line widths show flow. The two routes to the middle object carry one ticket each. The numbers at the right count tickets arriving at each object." %}

To resolve this issue, we can distribute the two tickets corresponding to the middle object over the two trajectories, one for each trajectory. Now, five tickets correspond to A and two tickets correspond to B. Conditioned on A and B, the probabilities of generating the middle object are $$1/5$$ and $$1/2$$, respectively. Marginalizing over the two trajectories, we obtain

$$
p(x_2)=\frac57\frac15+\frac27\frac12=\frac27.
$$

This is the main idea behind **Generative Flow Networks** (GFlowNets, <span id="cite-bengio2021"></span>[Bengio et al., 2021](#ref-bengio2021)). We would like to learn the local transition probabilities such that the resulting marginal distribution over the terminal objects coincides with the target distribution. Of course, in the molecular generation example, we cannot explicitly enumerate all possible molecules and assign tickets to them. How do we train the model in this case?

Before we discuss this, we need to decide how to turn a reward into a weight. A score such as a binding energy can be negative, whereas a weight has to be positive. From here on, $$R(x)$$ therefore denotes a **log reward**, and the positive target weight is $$w(x)=\exp R(x)$$. Note that adding a constant to all the scores leaves the probabilities unchanged. In the ticket example, the numbers 4, 2, and 1 are the weights $$w(x)$$, not the log rewards. Log rewards 4 and 2 would give a probability ratio $$e^4/e^2\approx 7.4$$ instead of 2.

## Part I: The Goal

### Sampling from Energy-Based Distributions

GFlowNet is a generative framework for sampling combinatorial objects from an energy-based (Boltzmann) distribution:

> **Target distribution.** The goal is to learn a policy $$p_\theta(x)$$ that approximates
>
> $$\begin{aligned}p^*(x)&=\frac{\exp R(x)}{Z},\\ Z&=\sum_{x\in\mathcal X}\exp R(x).\end{aligned}$$
>
> where $$R(x)$$ is the log reward (or negative energy), $$\mathcal{X}$$ is a finite set of objects, and $$Z$$ is the partition function — a normalizing constant that ensures the probabilities sum to one.
{: .block-definition }

In the above example, we can evaluate $$R(x)$$ for a given molecule $$x$$ by running a docking simulation. However, computing the normalization constant $$Z$$ requires summing over all possible molecules, which is intractable. Also, unlike the usual setting of training VAEs or diffusion models, we are only given access to the reward function and do not assume a dataset of samples from $$p^*(x)$$.

### Amortized Sampling

The standard way to sample from $$p^*(x)$$ without knowing $$Z$$ is Markov chain Monte Carlo (MCMC), e.g., Metropolis-Hastings, Langevin dynamics, or HMC. However, each run produces a single correlated chain of samples. When we need repeated samples from the same distribution, or from many related distributions, rerunning MCMC from scratch is wasteful.

GFlowNets amortize sampling by training a forward policy that constructs a fresh object through a sequence of decisions. Each decision usually requires a network evaluation; it is not a single forward pass for the whole object. Independent construction trajectories can be batched, and the training cost can pay off when many samples from the same target are needed.

There is a price for this. Unlike an MCMC chain, the learned policy does not automatically preserve the target distribution. Its sampling accuracy depends on training, exploration, and model capacity.

### Why Not RL?

Recall that in our toy example, the optimal policy for maximizing the expected reward can simply generate the first object with probability one. This is problematic if we would like to use the generated samples to estimate an expectation under the target distribution.

How about maximum entropy RL? Adding an entropy regularizer encourages the policy to generate diverse trajectories. However, as we saw in the previous example, the distribution over the terminal objects also depends on how many trajectories lead to each object. In Part V, we will see how a particular choice of reward shaping makes maximum entropy RL equivalent to the GFlowNet formulation.

## Part II: GFlowNet Basics

### DAG of States

In the ticket example, the difficulty came from an object with two construction routes. Does this happen when we build an actual molecule? Suppose we start with a benzene ring and attach two groups on opposite sides of the ring. At each step we choose either a hydroxyl group (–OH) or a methyl group (–CH₃). How many different molecules can we make?

{% include figure.liquid loading="eager" path="assets/img/blog/gflownet/fig_dag_molecules.svg" alt="Benzene branches to phenol or toluene. Both lead to p-cresol. Phenol can also give hydroquinone, and toluene can also give p-xylene." class="img-fluid mx-auto d-block" zoomable=true caption="The purple path adds –OH first and the teal path adds –CH₃ first. Both end at p-cresol. This example illustrates the construction process in <a href='https://jmlr.org/papers/v24/22-0364.html'>Bengio et al. (2023)</a>." %}

There are four sequences of choices but only three molecules. Look at p-cresol. Can we tell from its structure whether we went through phenol or toluene? The molecule keeps no record of which group we added first.

A GFlowNet represents this construction process as a **directed acyclic graph (DAG)**. Each node is a molecular structure and each arrow is an action that adds one group. The benzene ring itself contains a cycle, but the construction graph is acyclic because each step increases the number of groups on the ring.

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

{% include figure.liquid loading="eager" path="assets/img/blog/gflownet/fig_forward_policy.svg" alt="Two paths from the root to x₂ each have probability one seventh." class="img-fluid mx-auto d-block" zoomable=true caption="Follow the arrows from the left. Multiply the forward probabilities along each colored path, then add the two products. Together the paths deliver 2/7 of the probability to x₂. Pale arrows lead to other objects." %}

### The Key Difficulty

We would like to have $$p_\mathrm{F}(x) \approx p^*(x)$$ for every object $$x$$. However, even evaluating $$p_\mathrm{F}(x)$$ for a single object requires marginalizing over $$\mathcal{T}(x)$$. For example, consider how many different orders we could use to construct a molecule consisting of 20 atoms.

The key observation is that we can impose a sufficient condition for matching the two distributions. If we can construct a target distribution over trajectories whose marginal distribution over $$x$$ is $$p^*(x)$$, it suffices to match the probability of each individual trajectory. Summing both sides over the trajectories in $$\mathcal{T}(x)$$ then gives the desired equality for each object.

How do we construct such a target distribution over trajectories?

### Backward Policy

To define a target distribution over trajectories, we need a way to decompose each terminal object $$x$$ into a trajectory. The backward policy $$p_\mathrm{B}(s_{t-1} \mid s_t)$$ does this: given a state, it assigns probabilities to its parent states in the DAG. In the ticket example, it decides how the two tickets of the middle object are divided between A and B. Starting from a terminal state $$x$$ and repeatedly sampling parents, we trace a path back to the initial state $$s_0$$ — a trajectory in reverse.

For example, consider a set of ten distinct elements assembled in any order. A backward policy can remove one element uniformly at each step. Each of the $$10!$$ possible histories then has probability $$1/10!$$. For a general graph, the histories need not be equally likely. What matters is that their probabilities sum to one.

Does this always hold? Write $$p_\mathrm{B}(\tau\mid x)$$ for the product of backward transition probabilities. On a finite DAG with a unique source, every sequence of parent choices ends there. Consequently,

$$
\sum_{\tau\in\mathcal T(x)}p_\mathrm{B}(\tau\mid x)=1.
$$

We can therefore define a normalized target over paths by first drawing an object and then drawing its history,

$$
q_\mathrm{B}(\tau)=\frac{w(x)}{Z}p_\mathrm{B}(\tau\mid x).
$$

{% include figure.liquid loading="eager" path="assets/img/blog/gflownet/fig_backward_policy.svg" alt="From x₂, arrows point left to either parent with probability one half, then to the root with probability one." class="img-fluid mx-auto d-block" zoomable=true caption="Start at x₂ on the right. A uniform backward policy chooses either parent with probability 1/2. Each parent has only one predecessor, so the next step is certain. These probabilities are conditional on having finished at x₂." %}

### Two ways to divide the tickets

Recall that we arbitrarily assigned one ticket to each of the two trajectories leading to the middle object. In general, the reward determines the total probability assigned to an object, and the backward policy determines how we distribute this probability over its trajectories. We can either fix this policy, e.g., to be uniform over the parents, or learn it jointly with the forward policy.

Let's check this with the opening example. In the following diagrams, the branches A and B are labeled $$s_1$$ and $$s_2$$. The tree has one history per object, so the backward policy has nothing to decide. Adding the second route to $$x_2$$ lets us choose the split, and we first take the uniform one.

{% include figure.liquid loading="eager" path="assets/img/blog/gflownet/fig_example_tree.svg" alt="The tree sends six sevenths through s₁ and one seventh through s₂." class="img-fluid mx-auto d-block" zoomable=true caption="Each terminal has a unique history. Its positive weight w(x) counts tickets. Six tickets pass through s₁, and four of those six end at x₁, giving the branch probability 2/3." %}

{% include figure.liquid loading="eager" path="assets/img/blog/gflownet/fig_example_shared.svg" alt="A second route to x₂ changes the first split to five sevenths and two sevenths." class="img-fluid mx-auto d-block" zoomable=true caption="Give one of the two tickets for x₂ to each parent. The lower branch now carries 2/7 of the probability. The three terminal weights stay fixed." %}

Now choose a different split. Give three quarters of the middle object's weight to $$s_1$$ and one quarter to $$s_2$$. The two routes now carry 1.5 and 0.5 units. The probability of taking $$s_1$$ rises to $$5.5/7$$, but the middle object still gets $$2/7$$. **The distribution over construction histories changed. The distribution over objects stayed fixed.**

### Flows

We would like $$p_\mathrm{F}(\tau)=q_\mathrm{B}(\tau)$$. Evaluating the right side requires the partition function, so we introduce a trainable estimate $$Z_\theta$$ and compare the two flows instead.

$$
\begin{aligned}
f_\mathrm{F}(\tau)&=Z_\theta p_\mathrm{F}(\tau),\\
f_\mathrm{B}(\tau)&=\exp R(x)\,p_\mathrm{B}(\tau\mid x).
\end{aligned}
$$

Here $$Z_\theta$$ is a trainable scalar, the model's estimate of the partition function. The left side $$f_\mathrm{F}(\tau)$$ is the forward flow (unnormalized forward probability), and the right side $$f_\mathrm{B}(\tau)$$ is the backward flow (unnormalized backward probability). These trajectory-wise unnormalized densities are called flows, hence the name Generative *Flow* Network.

---

## Part III: Training Objectives

### Trajectory Balance (TB)

The trajectory balance objective (<span id="cite-malkin2022"></span>[Malkin et al., 2022](#ref-malkin2022)) directly enforces the equality $$f_\mathrm{F}(\tau) = f_\mathrm{B}(\tau)$$ for complete trajectories. If the equality holds, then $$\log(f_\mathrm{F} / f_\mathrm{B}) = 0$$. Squaring this log-ratio gives a loss that is zero when the flows match and positive otherwise:

> **Trajectory Balance.** For a trajectory $$\tau = (s_0, \ldots, s_T = x)$$:
>
> $$\mathcal L_\mathrm{TB}(\tau)=\left(\log\frac{f_\mathrm{F}(\tau)}{f_\mathrm{B}(\tau)}\right)^2$$
>
> The loss is zero when the forward flow $$Z_\theta \prod p_\mathrm{F}$$ equals the backward flow $$\exp R(x) \prod p_\mathrm{B}$$ for every trajectory.
{: .block-definition }

TB trains a scalar $$Z_\theta$$ alongside the policies, without requiring a separate flow estimate at every intermediate state. Its whole-trajectory residual couples early decisions directly to the terminal weight. This can help credit assignment, but the benefit depends on trajectory length, exploration, and the competing objective; it is not a guarantee of easy optimization.

Why is matching paths enough? Suppose the residual vanishes on every path, with positive policies on the graph edges. Sum the balance equations for one terminal object,

$$
\begin{aligned}
Z_\theta p_\mathrm{F}(x)
&=w(x)\sum_{\tau\in\mathcal T(x)}p_\mathrm{B}(\tau\mid x)\\
&=w(x).
\end{aligned}
$$

Sum again over objects. The forward process ends somewhere with probability one, so $$Z_\theta=\sum_x w(x)$$. This proves both normalization and the required terminal law.

For the path through A to the middle object, the two sides agree because $$7(5/7)(1/5)=2(1/2)=1$$. If we mistakenly keep the old first probability of $$6/7$$, the log error on that path becomes $$\log(6/5)$$.

{% include figure.liquid loading="eager" path="assets/img/blog/gflownet/fig_trajectory_balance.svg" alt="Four paths carry flows 4, 1, 1 and 1. The two shaded paths both end at x₂." class="img-fluid mx-auto d-block" zoomable=true caption="Each row checks one path. The forward column multiplies its probability by Z = 7. The backward column multiplies the terminal weight by the conditional probability of that history. The two shaded rows each contribute one unit to x₂." %}

### Detailed Balance (DB)

TB applies to entire trajectories, which can be long. Can we impose a condition on a single transition instead? The detailed balance objective (<span id="cite-bengio2023"></span>[Bengio et al., 2023](#ref-bengio2023); <span id="cite-deleu2022"></span>[Deleu et al., 2022](#ref-deleu2022)) does this, one edge at a time. The idea comes from detailed balance in Markov chain theory: in a reversible chain at equilibrium, probability flux along each edge must be equal in both directions.

> **Detailed Balance.** Write $$u=s_{t-1}$$ and $$v=s_t$$ for the two ends of an edge.
>
> $$\mathcal L_\mathrm{DB}(u,v)=\left(\log\frac{f_\theta(u)\,p_\mathrm{F}(v\mid u)}{f_\theta(v)\,p_\mathrm{B}(u\mid v)}\right)^2$$
>
> where $$f_\theta(s)$$ is a learned state flow — the total flow through state $$s$$. At the terminal states, it is fixed by the reward, $$f_\theta(x) = \exp R(x)$$. At the initial state, it is trainable and plays the role of the partition function, $$f_\theta(s_0) = Z_\theta$$.
{: .block-definition }

In the ticket example, the state flow of A is five. On the edge from A to the middle object, the flow computed from either end is $$5(1/5)=2(1/2)=1$$, as shown in the diagram below. On the edge from A to $$x_1$$, it is $$5(4/5)=4\cdot 1$$, since $$x_1$$ has no other parent.

{% include figure.liquid loading="eager" path="assets/img/blog/gflownet/fig_detailed_balance.svg" alt="The edge from s₁ to x₂ carries one unit, computed as five times one fifth or two times one half." class="img-fluid mx-auto d-block" zoomable=true caption="The same edge viewed from each end. One fifth of the five units leaving s₁ goes to x₂. Looking backward, half of the two units arriving at x₂ came from s₁. Both calculations give one unit." %}

Each transition now has its own loss, so we can train on a single edge without waiting for the complete trajectory. What do we lose? First, the model must learn the state flow $$f_\theta(s)$$, an additional neural network that estimates how much total flow passes through each intermediate state. Second, the reward appears only in the loss of the last edge. An earlier edge compares two outputs of the network, so the information about the reward has to travel backward, one edge at a time.

For example, suppose that the model believes $$Z_\theta=14$$ and $$f_\theta(\mathrm{A})=f_\theta(\mathrm{B})=7$$ and chooses A with probability $$1/2$$. Both edges leaving the initial state have zero loss, since $$14(1/2)=7\cdot 1$$, even though the correct flows are 7, 5, and 2. Only the edges into the terminal objects reveal the mistake. In TB, by contrast, the first decision and the reward appear in the same residual.

### Sub-Trajectory Balance (SubTB)

TB enforces balance over the full trajectory (a global residual); DB enforces balance over single edges (local but requires learning state flows). Sub-trajectory balance (<span id="cite-madan2023"></span>[Madan et al., 2023](#ref-madan2023)) interpolates between the two by enforcing balance on sub-trajectories of arbitrary length $$\ell$$.

> **Sub-Trajectory Balance.** Let $$j=i+\ell$$. The forward and backward flows along the segment from $$s_i$$ to $$s_j$$ are
>
> $$\begin{aligned}F_{ij}&=f_\theta(s_i)\prod_{t=i+1}^{j}p_\mathrm{F}(s_t\mid s_{t-1}),\\ B_{ij}&=f_\theta(s_j)\prod_{t=i+1}^{j}p_\mathrm{B}(s_{t-1}\mid s_t).\end{aligned}$$
>
> $$\mathcal L_\mathrm{SubTB}(s_i,\ldots,s_j)=\left(\log\frac{F_{ij}}{B_{ij}}\right)^2.$$
>
> Here $$f_\theta(s)$$ is the learned state flow. Setting $$\ell = 1$$ recovers DB; setting $$i = 0$$, $$\ell = T$$, and using the boundary conditions $$f_\theta(s_0) = Z_\theta$$, $$f_\theta(x) = \exp R(x)$$ recovers TB.
{: .block-definition }

How are the three conditions related? If we multiply the detailed balance equations along a segment, every internal state flow appears on both sides and cancels. Only the two endpoint flows remain, which gives the condition on the segment. For a complete path, the endpoint flows are $$Z_\theta$$ and $$w(x)$$, and we obtain TB. Hence, satisfying detailed balance on every edge also guarantees that we sample each object with probability proportional to its weight.

In practice, SubTB sums losses over all sub-trajectories of all lengths within a sampled trajectory, optionally weighting shorter sub-trajectories more heavily. This interpolates between local credit assignment (DB) and global credit assignment (TB), and often trains more stably than either alone.

### Flow Matching

All of the above conditions rely on a backward policy. Can we do without it? The first GFlowNet paper ([Bengio et al., 2021](#ref-bengio2021)) used an objective called flow matching (not to be confused with the flow matching used in continuous normalizing flows), which learns the flow on each edge. It enforces flow conservation at each intermediate state: the total incoming flow must equal the total outgoing flow, like water in a pipe network. In the ticket example, five units enter A, and four and one units leave it.

Conservation alone does not determine where the flow ends. For example, sending one unit along each of the four paths also conserves the flow at A and B, but it delivers 1, 2, and 1 units to the three objects. We therefore also require that the total flow arriving at each terminal object equals its weight $$\exp R(x)$$. The forward policy then chooses each edge with probability proportional to its flow. This is conceptually clean but requires summing over all parents and children of each state, which can be expensive for states with many neighbors.

### Computable Losses, Difficult Exploration

For a sampled trajectory, the TB residual is computable without enumerating the terminal distribution or estimating its normalizer separately. We can compute its gradient by backpropagating through the log-probabilities on that trajectory, without a REINFORCE estimator.

Does the trajectory have to come from the current policy? In policy gradient methods, it does, unless we correct for the mismatch, since the objective is an expectation under the current policy. Here, the balance condition has to hold on every trajectory separately. In the ticket example, we have to balance each of the four paths, no matter how often we look at each of them. The distribution of the training trajectories only decides which paths we check more often. As long as every path has some chance of being checked, the loss vanishes for the same solution. Hence, we can train on replayed trajectories without reweighting them.

However, the fact that we can evaluate the loss on a given trajectory does not imply that we can easily minimize it. We need to jointly learn the forward policy, the normalization constant, and possibly the backward policy. In particular, we can achieve a small loss on all the trajectories in a replay buffer even when we have never visited a region with high target probability. This motivates the discussion on exploration below.

---

## Part IV: The Training Loop

### Off-Policy Training with Replay

Since we can train on trajectories from any source, we can store and reuse the ones we have already evaluated. This gives the following RL-style loop:

1. **Collect** trajectories $$\{\tau^{(b)}\}_{b=1}^{B_1}$$ using the current forward policy $$p_\mathrm{F}$$.
2. **Store** these trajectories in a replay buffer $$\mathcal{B}$$.
3. **Train** the forward policy on a batch $$\{\tau^{(b)}\}_{b=1}^{B_2}$$ sampled from the replay buffer, minimizing $$\mathcal{L}_\mathrm{TB}$$, $$\mathcal{L}_\mathrm{DB}$$, or $$\mathcal{L}_\mathrm{SubTB}$$.

This is an off-policy algorithm: training uses replayed trajectories, not only fresh ones. "Off-policy" means the trajectories used for training were not necessarily generated by the current policy; they may come from an earlier version stored in the replay buffer. Replay matters because reward evaluation is often expensive, such as docking simulations that take seconds per molecule. Replaying past trajectories extracts more learning signal per reward evaluation.

In practice, most implementations mix on-policy samples (fresh trajectories from the current $$p_\mathrm{F}$$) with replayed trajectories. The on-policy samples ensure the model keeps exploring new regions of the DAG, while the replay buffer provides a stable training distribution and prevents the model from forgetting high-reward regions it discovered earlier.

### Exploration

A pure on-policy GFlowNet only visits states reachable under its current forward policy. Until the policy visits a high-reward region, it gets no direct training signal from trajectories ending there. This is the same exploration challenge that plagues RL.

Common strategies include $$\epsilon$$-greedy exploration, tempering the forward policy, and prioritized replay buffers. In $$\epsilon$$-greedy exploration, the sampler takes a uniformly random action with probability $$\epsilon$$ instead of sampling from $$p_\mathrm{F}$$. Tempering raises the policy temperature to flatten the distribution and encourage more random choices. Prioritized replay oversamples high-reward trajectories so the model gets more training signal from the best discoveries.

These strategies construct each candidate from scratch. If we have already found a good candidate, we can also look for better ones nearby. In our work on local search (<span id="cite-kim2024gflownet"></span>[Kim et al., 2024](#ref-kim2024gflownet)), we undo the last few steps of a candidate using the backward policy and rebuild it using the forward policy. Since the new candidate is again produced by a sequence of construction steps, we also obtain the trajectory that we need for training.

### Backward Policy Design

In Part II, we saw that changing the backward policy does not change the target distribution over objects. Why should we care about its choice? The argument assumes that the loss is zero on every path. In practice, we only train on the paths we have visited, and the backward policy decides how much of the weight of an object is assigned to those paths.

**Uniform** backward policy assigns equal probability to all parent states. This is the simplest option. However, when an object can be constructed in many different ways, most of its weight is assigned to paths that we may never visit.

**Learned** backward policies are trained jointly with the forward policy. The backward policy can then move the weight toward the paths that the forward policy actually takes, so that the two are easier to match. The downside is more parameters and potential instability from co-adaptation.

To see what can go wrong, suppose that we have never visited the path through B to the middle object. With a uniform backward policy, the three remaining paths carry 4, 1, and 1 units. The model can balance all of them with $$Z_\theta=6$$ and generate the middle object with probability $$1/6$$ instead of $$2/7$$. If we assign both tickets of the middle object to the path we have visited, the same procedure gives $$Z_\theta=7$$ and the correct probability $$2/7$$. This is the idea behind the **pessimistic backward policy** (<span id="cite-jang2024"></span>[Jang et al., 2024](#ref-jang2024)), which assigns more of the weight of each object to the observed trajectories.

### Evaluation

How do we know whether the training was successful? In our molecular generation example, we wanted candidates that are both good and different from each other. This suggests two measures:

- **Reward quality:** average reward of the top-$$k$$ generated samples, or the fraction of samples exceeding a reward threshold.
- **Diversity:** number of distinct modes discovered. This is domain-specific — for molecules, it might be the number of structurally distinct scaffolds; for sequences, the number of distinct high-affinity families.

However, even if a sampler achieves both high reward and high diversity, does it necessarily sample from the target distribution? In our toy example, a uniform sampler covers all three objects, but it generates the least likely object with probability $$1/3$$, more than twice its target probability of $$1/7$$. When we can enumerate all the objects or have a trusted reference, we should therefore also compare how often each object is generated with its target probability.

## Part V: Connections to Existing Frameworks

So far, we have derived the training objectives of GFlowNets starting from the requirement that the probability of generating a terminal object should be proportional to $$\exp R(x)$$. In this section, we will see how we can arrive at similar objectives starting from maximum entropy RL, variational inference, and generative modeling on the space of trajectories.

### Maximum-Entropy RL

In Part I, we asked whether maximum entropy RL already solves our problem. Suppose we maximize the expected log reward plus the entropy of the forward path distribution. The optimum assigns each path probability proportional to its terminal weight. Indeed, if $$q(\tau)\propto w(x)$$, this objective equals a constant minus the KL divergence from $$p_\mathrm{F}$$ to $$q$$. We are back to the biased answer $$4/9$$, because the uncorrected path distribution counts the middle object twice.

The backward policy supplies the missing correction, and the RL connection becomes precise once it is fixed. The backward policy lifts the terminal target over objects into a target over complete trajectories:

$$q_\mathrm{B}(\tau) = \frac{\exp R(x)}{Z} \prod_{t=1}^{T} p_\mathrm{B}(s_{t-1} \mid s_t)$$

where $$\tau = (s_0, \ldots, s_T = x)$$. The forward policy should match this path distribution. Equivalently, the forward policy solves a maximum-entropy RL problem whose terminal reward is $$R(x)$$ and whose shaped reward at every step, including the last one, is

$$r(s_{t-1}, s_t) = \log p_\mathrm{B}(s_{t-1} \mid s_t).$$

In the ticket example with a uniform backward policy, each of the two paths to the middle object receives an additive correction of $$-\log 2$$, which halves its weight. In general, backward-policy probabilities define the dense reward shaping over construction paths. Tiapkin et al. make this entropy-regularized RL equivalence explicit (<span id="cite-tiapkin2024"></span>[Tiapkin et al., 2024](#ref-tiapkin2024)), and Deleu et al. develop the same control view for multi-path discrete inference (<span id="cite-deleu2024control"></span>[Deleu et al., 2024](#ref-deleu2024control)).

Note that this equivalence assumes a fixed backward policy. With fixed $$p_\mathrm{B}$$, the shaped reward is fixed. With learned $$p_\mathrm{B}$$, the dense reward changes during training.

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

Can we also avoid learning $$Z_\theta$$? If the policies are balanced, $$-a(\tau)$$ equals $$\log Z$$ on every path. Hence, it suffices to check that $$a(\tau)$$ does not vary from one path to the next. To derive the corresponding loss, hold the policies and the trajectory sampling distribution $$W$$ fixed. The expected squared residual is

$$
\operatorname{Var}_W[a]+(\mathbb E_W[a]+\log Z_\theta)^2.
$$

Minimizing over the scalar $$\log Z_\theta$$ removes the second term. The first term gives us the *log-variance* objective, also known as VarGrad.

$$\mathcal L_\mathrm{LV}=\operatorname{Var}_{\tau\sim W}[a(\tau)].$$

Here $$W$$ is the trajectory sampling distribution used to estimate the loss. When $$W$$ is the current forward policy, the gradient with respect to the forward policy again agrees with that of the KL divergence, up to the factor of two. Note that this agreement concerns the forward policy only and does not automatically apply to a trainable backward policy. For other choices of the divergence between the two distributions over trajectories, see <span id="cite-zimmermann2022"></span>[Zimmermann et al. (2022)](#ref-zimmermann2022).

### Continuous-Time Generative Models

So far, we have constructed an object using a few discrete choices. A diffusion model also constructs a sample step by step, using many small Gaussian steps. Can we train such a sampler with the same objective?

For a finite number of steps, nothing changes. The ratio $$p_\mathrm{F}(\tau)/q_\mathrm{B}(\tau)$$ is a product over the steps, and its logarithm is $$a(\tau)+\log Z$$. The constant does not affect the variance, so the log-variance loss compares $$p_\mathrm{F}$$ and $$q_\mathrm{B}$$ directly. As the steps become smaller, the probability of each individual path vanishes, but the ratio has a limit under suitable conditions. This limit is called the *Radon-Nikodym derivative* $$dP/dQ$$, where $$P$$ and $$Q$$ are the continuous-time counterparts of $$p_\mathrm{F}$$ and $$q_\mathrm{B}$$. We discuss such ratios in the post on [Jarzynski's equality and diffusion models](/blog/2026/path-measures-generative-models/). The log-variance loss becomes

$$\mathcal{L}_\mathrm{LV}(P, Q) = \operatorname{Var}_{\tau \sim W}\left[\log \frac{dP}{dQ}(\tau)\right],$$

which still asks whether the log-ratio takes the same value on every path. Richter and Berner introduced this log-variance objective for learned diffusion samplers from unnormalized densities (<span id="cite-richter2024"></span>[Richter and Berner, 2024](#ref-richter2024)). Berner et al. later made the discrete-to-continuous connection explicit, showing how GFlowNet objectives converge to their continuous-time counterparts as the steps become smaller (<span id="cite-berner2026"></span>[Berner et al., 2026](#ref-berner2026)).

This connection lets us use ideas from one side on the other. For example, diffusion samplers can be trained with sub-trajectory objectives and replay buffers (<span id="cite-zhang2024dgfs"></span>[Zhang et al., 2024](#ref-zhang2024dgfs); <span id="cite-sendera2024"></span>[Sendera et al., 2024](#ref-sendera2024)). Adjoint Matching and Adjoint Sampling consider the same problem of sampling in proportion to a reward but formulate it as controlling the drift of a diffusion process (<span id="cite-domingo2025"></span>[Domingo i Enrich et al., 2025](#ref-domingo2025); <span id="cite-havens2025"></span>[Havens et al., 2025](#ref-havens2025)).

---

## FAQ

**Does GFlowNet work better than RL?**

It depends on what we measure. In the ticket example, always choosing the highest reward wins on mean reward and loses on distributional accuracy. For discovery, compare methods under the same reward-evaluation budget and report both quality and coverage.

**Do we really need energy-based sampling? Why not RL with diversity regularization?**
It depends on whether you need the *correct* distribution or merely a diverse set. If you need samples from the Boltzmann distribution, for example to compute expectations in statistical mechanics or Bayesian posterior inference, diversity regularization does not give the right answer. It produces a heuristically diverse set with no guarantees about relative probabilities. If diversity is a soft goal rather than a distributional requirement, adding diversity bonuses to RL is simpler.

**Isn't GFlowNet just variational inference?**
In my view, yes, with two practical innovations that make it work for constructive generation. First, the DAG structure provides a natural factorization of the variational distribution over trajectories. Second, the squared log-ratio loss enables off-policy training, so past trajectories can be reused instead of requiring fresh samples from the current variational distribution. The contribution is the problem formulation, using RL-style interactive training to sample from energy-based distributions over structured objects, more than the specific algorithm.

---

## Conclusion

In this post, we considered the problem of amortized sampling from an energy-based distribution over combinatorial objects given access to the energy function. The main difficulty was that evaluating the probability of a single object requires marginalizing over all possible construction orders. By introducing a backward policy, we obtained regression objectives that we can evaluate on individual trajectories. Once trained, we can repeatedly sample from the learned forward policy.

Coming back to the molecular generation example, there are two separate questions. How well does the learned policy sample from the distribution specified by the reward function? Also, how well does the reward function, e.g., a docking score, reflect the property we would like to optimize? Even a perfect sampler would leave the second question open, which is why we still need experimental validation of the generated candidates.

---

## References

- <span id="ref-bengio2021"></span>E. Bengio, M. Jain, M. Korablyov, D. Precup, and Y. Bengio, "Flow network based generative models for non-iterative diverse candidate generation," *NeurIPS*, 2021. [NeurIPS](https://proceedings.neurips.cc/paper/2021/hash/e614f646836aaed9f89ce58e837e2310-Abstract.html). <a href="#cite-bengio2021" class="reversefootnote" role="doc-backlink">↩</a>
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

- <span id="ref-jang2024"></span>H. Jang, Y. Jang, M. Kim, J. Park, and S. Ahn, "Pessimistic Backward Policy for GFlowNets," *NeurIPS*, 2024. [Paper](https://arxiv.org/abs/2405.16012). <a href="#cite-jang2024" class="reversefootnote" role="doc-backlink">↩</a>
