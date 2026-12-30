---
layout: post
title: "Generative Flow Networks"
date: 2026-03-14
last_updated: 2026-12-30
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

From here on, $$R(x)$$ denotes a **log reward**, so the positive target weight is $$w(x)=\exp R(x)$$. Log rewards 4 and 2 give a probability ratio $$e^4/e^2\approx 7.4$$. This differs from assigning positive weights 4 and 2, which gives a ratio of 2. The distinction matters in the worked examples above.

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

MCMC methods such as Metropolis-Hastings, Langevin dynamics, and HMC can sample from $$p^*(x)$$ without knowing $$Z$$, but each run produces a single correlated chain of samples. When we need repeated samples from the same distribution, or from many related distributions, rerunning MCMC from scratch is wasteful.

GFlowNets amortize sampling by training a forward policy that constructs a fresh object through a sequence of decisions. Each decision usually requires a network evaluation; it is not a single forward pass for the whole object. Independent construction trajectories can be batched, and the training cost can pay off when many samples from the same target are needed.

Unlike an MCMC chain, the learned policy does not automatically preserve the target distribution. Its sampling accuracy depends on training, exploration, and model capacity.

### Why Not RL?

Recall that in our toy example, the optimal policy for maximizing the expected reward can simply generate the first object with probability one. This is problematic if we would like to use the generated samples to estimate an expectation under the target distribution.

How about maximum entropy RL? Adding an entropy regularizer encourages the policy to generate diverse trajectories. However, as we saw in the previous example, the distribution over the terminal objects also depends on how many trajectories lead to each object. In Part V, we will see how a particular choice of reward shaping makes maximum entropy RL equivalent to the GFlowNet formulation.

## Part II: GFlowNet Basics

### DAG of States

Suppose we start with a benzene ring and attach two groups on opposite sides of the ring. At each step we choose either a hydroxyl group (–OH) or a methyl group (–CH₃). How many different molecules can we make?

{% include figure.liquid loading="eager" path="assets/img/blog/gflownet/fig_dag_molecules.svg" alt="Benzene branches to phenol or toluene. Both lead to p-cresol. Phenol can also give hydroquinone, and toluene can also give p-xylene." class="img-fluid mx-auto d-block" zoomable=true caption="The purple path adds –OH first and the teal path adds –CH₃ first. Both end at p-cresol. This example illustrates the construction process in <a href='https://jmlr.org/papers/v24/22-0364.html'>Bengio et al. (2023)</a>." %}

There are four sequences of choices but only three molecules. Look at p-cresol. Can we tell from its structure whether we went through phenol or toluene? The molecule keeps no record of which group we added first.

A GFlowNet represents this construction process as a **directed acyclic graph (DAG)**. Each node is a molecular structure and each arrow is an action that adds one group. The benzene ring itself contains a cycle, but the construction graph is acyclic because each step increases the number of groups on the ring.

- The **initial state** $$s_0$$ is the benzene ring.
- The **intermediate states** $$s_1$$ and $$s_2$$ are phenol and toluene.
- The **terminal states** $$x_1$$, $$x_2$$, and $$x_3$$ are the three completed molecules.

{% include figure.liquid loading="eager" path="assets/img/blog/gflownet/fig_dag_abstract.svg" alt="The two paths from s₀ through s₁ and s₂ merge at x₂, p-cresol." class="img-fluid mx-auto d-block" zoomable=true caption="Replace each structure by a state label and we recover the ticket example. Phenol and toluene play the roles of A and B. The two tickets for p-cresol belong to the same terminal state, x₂." %}

### Forward Policy

The forward policy $$p_\mathrm{F}(s_t \mid s_{t-1})$$ is a learned distribution over next states given the current state — a neural network that looks at the current partial object and decides what to add next. A trajectory $$\tau = (s_0, s_1, \ldots, s_T = x)$$ is a complete path from the initial state to a terminal state. Its probability is the product of all transition probabilities along the path:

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

For a set of ten distinct elements assembled in any order, a backward policy can remove one element uniformly at each step. Each of the $$10!$$ possible histories then has probability $$1/10!$$. For a general graph, the histories need not be equally likely. What matters is that their probabilities sum to one.

Write $$p_\mathrm{B}(\tau\mid x)$$ for the product of backward transition probabilities. On a finite DAG with a unique source, every sequence of parent choices ends there. Consequently,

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

The trajectory balance objective (<span id="cite-malkin2022"></span>[Malkin et al., 2022](#ref-malkin2022)) directly enforces the flow-matching condition for complete trajectories. If $$f_\mathrm{F}(\tau) = f_\mathrm{B}(\tau)$$, then $$\log(f_\mathrm{F} / f_\mathrm{B}) = 0$$. Squaring this log-ratio gives a loss that is zero when the flows match and positive otherwise:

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

TB applies to entire trajectories, which can be long. The detailed balance objective (<span id="cite-bengio2023"></span>[Bengio et al., 2023](#ref-bengio2023); <span id="cite-deleu2022"></span>[Deleu et al., 2022](#ref-deleu2022)) breaks this into individual transitions, one edge at a time. The idea comes from detailed balance in Markov chain theory: in a reversible chain at equilibrium, probability flux along each edge must be equal in both directions.

> **Detailed Balance.** Write $$u=s_{t-1}$$ and $$v=s_t$$ for the two ends of an edge.
>
> $$\mathcal L_\mathrm{DB}(u,v)=\left(\log\frac{f_\theta(u)\,p_\mathrm{F}(v\mid u)}{f_\theta(v)\,p_\mathrm{B}(u\mid v)}\right)^2$$
>
> where $$f_\theta(s)$$ is a learned state flow — the total flow through state $$s$$. Boundary conditions: $$f_\theta(s_0) = Z_\theta$$ and $$f_\theta(x) = \exp R(x)$$ for terminal states.
{: .block-definition }

DB provides local credit assignment: each transition gets its own loss signal, so early transitions receive direct feedback rather than waiting for the terminal reward. The trade-off is that the model must learn the state flow function $$f_\theta(s)$$, an additional neural network that estimates how much total flow passes through each intermediate state.

On the edge from A to the middle object, the flow computed from either end is $$5(1/5)=2(1/2)$$. The diagram shows both calculations. For comparison, an edge with forward probability 2/5 from a state of flow five would carry two units. If its child has no other parent, the backward probability is one and the child’s flow is two.

{% include figure.liquid loading="eager" path="assets/img/blog/gflownet/fig_detailed_balance.svg" alt="The edge from s₁ to x₂ carries one unit, computed as five times one fifth or two times one half." class="img-fluid mx-auto d-block" zoomable=true caption="The same edge viewed from each end. One fifth of the five units leaving s₁ goes to x₂. Looking backward, half of the two units arriving at x₂ came from s₁. Both calculations give one unit." %}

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

To see the cancellation, multiply the detailed balance equations along a segment. Every internal state flow appears on both sides. Only the two endpoint flows remain. For a complete path, the boundary conditions are $$f_\theta(s_0)=Z_\theta$$ and $$f_\theta(x)=w(x)$$.

In practice, SubTB sums losses over all sub-trajectories of all lengths within a sampled trajectory, optionally weighting shorter sub-trajectories more heavily. This interpolates between local credit assignment (DB) and global credit assignment (TB), and often trains more stably than either alone.

### Flow Matching

An alternative to the balance conditions is flow matching (not to be confused with the flow matching used in continuous normalizing flows). This is the original training objective from the first GFlowNet paper ([Bengio et al., 2021](#ref-bengio2021)). It enforces flow conservation at each intermediate state: the total incoming flow must equal the total outgoing flow, like water in a pipe network. This is conceptually clean but requires summing over all parents and children of each state, which can be expensive for states with many neighbors.

### Computable Losses, Difficult Exploration

For a sampled trajectory, the TB residual is computable without enumerating the terminal distribution or estimating its normalizer separately. Its gradient is backpropagation through the log-probabilities on that trajectory. Replayed trajectories can therefore support off-policy updates without a REINFORCE estimator for each TB regression step.

However, the fact that we can evaluate the loss on a given trajectory does not imply that we can easily minimize it. We need to jointly learn the forward policy, the normalization constant, and possibly the backward policy. In particular, we can achieve a small loss on all the trajectories in a replay buffer even when we have never visited a region with high target probability. This motivates the discussion on exploration below.

---

## Part IV: The Training Loop

### Off-Policy Training with Replay

GFlowNet training follows an RL-style loop:

1. **Collect** trajectories $$\{\tau^{(b)}\}_{b=1}^{B_1}$$ using the current forward policy $$p_\mathrm{F}$$.
2. **Store** these trajectories in a replay buffer $$\mathcal{B}$$.
3. **Train** the forward policy on a batch $$\{\tau^{(b)}\}_{b=1}^{B_2}$$ sampled from the replay buffer, minimizing $$\mathcal{L}_\mathrm{TB}$$, $$\mathcal{L}_\mathrm{DB}$$, or $$\mathcal{L}_\mathrm{SubTB}$$.

This is an off-policy algorithm: training uses replayed trajectories, not only fresh ones. "Off-policy" means the trajectories used for training were not necessarily generated by the current policy; they may come from an earlier version stored in the replay buffer. Replay matters because reward evaluation is often expensive, such as docking simulations that take seconds per molecule. Replaying past trajectories extracts more learning signal per reward evaluation.

In practice, most implementations mix on-policy samples (fresh trajectories from the current $$p_\mathrm{F}$$) with replayed trajectories. The on-policy samples ensure the model keeps exploring new regions of the DAG, while the replay buffer provides a stable training distribution and prevents the model from forgetting high-reward regions it discovered earlier.

### Exploration

A pure on-policy GFlowNet only visits states reachable under its current forward policy. Until the policy visits a high-reward region, it gets no direct training signal from trajectories ending there. This is the same exploration challenge that plagues RL.

Common strategies include $$\epsilon$$-greedy exploration, tempering the forward policy, and prioritized replay buffers. In $$\epsilon$$-greedy exploration, the sampler takes a uniformly random action with probability $$\epsilon$$ instead of sampling from $$p_\mathrm{F}$$. Tempering raises the policy temperature to flatten the distribution and encourage more random choices. Prioritized replay oversamples high-reward trajectories so the model gets more training signal from the best discoveries.

Some recent work combines GFlowNets with local search (<span id="cite-kim2024gflownet"></span>[Kim et al., 2024](#ref-kim2024gflownet)): generate a candidate with the forward policy, improve it with local perturbations such as swapping one atom for another, and add the improved candidate to the replay buffer.

### Backward Policy Design

The backward policy $$p_\mathrm{B}$$ is a design choice with real consequences. It determines how the target distribution over trajectories decomposes reward across construction paths.

**Uniform** backward policy assigns equal probability to all parent states. This is the simplest option and works well when the DAG has uniform branching. But in DAGs where some states have many parents, the uniform backward policy spreads reward thinly across many trajectories, making each one a weak training signal.

**Learned** backward policies are trained jointly with the forward policy. The backward policy can concentrate reward on fewer trajectories, giving the forward policy a stronger signal. The downside is more parameters and potential instability from co-adaptation.

A **pessimistic backward policy** addresses a different failure. Suppose we have seen only one of the two paths to the middle object. With a uniform backward policy, just half its weight appears on the observed path. PBP-GFN allocates more of the object's flow to observed trajectories to reduce this gap (<span id="cite-jang2024"></span>[Jang et al., 2024](#ref-jang2024)).

### Evaluation

For discovery applications, two useful measures are:

- **Reward quality:** average reward of the top-$$k$$ generated samples, or the fraction of samples exceeding a reward threshold.
- **Diversity:** number of distinct modes discovered. This is domain-specific — for molecules, it might be the number of structurally distinct scaffolds; for sequences, the number of distinct high-affinity families.

These do not establish reward-proportional sampling. Where enumeration or a trusted reference is available, also compare empirical terminal frequencies with the normalized target weights, at a matched reward-evaluation budget.

For the molecular generation example, we would like to obtain many distinct high-reward candidates for experimental validation. However, even if a sampler achieves both high reward and high diversity, does it necessarily sample from the target distribution? In our toy example, a uniform sampler covers all three objects, but it generates the least likely object with probability $$1/3$$, more than twice its target probability of $$1/7$$.

## Part V: Connections to Existing Frameworks

So far, we have derived the training objectives of GFlowNets starting from the requirement that the probability of generating a terminal object should be proportional to $$\exp R(x)$$. In this section, we will see how we can arrive at similar objectives starting from maximum entropy RL, variational inference, and generative modeling on the space of trajectories.

### Maximum-Entropy RL

Suppose we maximize expected log reward plus the entropy of the forward path distribution. The optimum assigns each path probability proportional to its terminal weight. Indeed, if $$q(\tau)\propto w(x)$$, this objective equals a constant minus the KL divergence from $$p_\mathrm{F}$$ to $$q$$. We are back to the biased answer $$4/9$$, because the uncorrected path distribution counts the middle object twice.

The backward policy supplies the missing correction, and the RL connection becomes precise once it is fixed. The backward policy lifts the terminal target over objects into a target over complete trajectories:

$$q_\mathrm{B}(\tau) = \frac{\exp R(x)}{Z} \prod_{t=1}^{T} p_\mathrm{B}(s_{t-1} \mid s_t)$$

where $$\tau = (s_0, \ldots, s_T = x)$$. The forward policy should match this path distribution. Equivalently, the forward policy solves a maximum-entropy RL problem whose terminal reward is $$R(x)$$ and whose intermediate shaped reward is

$$r(s_{t-1}, s_t) = \log p_\mathrm{B}(s_{t-1} \mid s_t).$$

In the ticket example with a uniform backward policy, each of the two paths to the middle object receives an additive correction of $$-\log 2$$, which halves its weight. In general, backward-policy probabilities define the dense reward shaping over construction paths. Tiapkin et al. make this entropy-regularized RL equivalence explicit (<span id="cite-tiapkin2024"></span>[Tiapkin et al., 2024](#ref-tiapkin2024)), and Deleu et al. develop the same control view for multi-path discrete inference (<span id="cite-deleu2024control"></span>[Deleu et al., 2024](#ref-deleu2024control)).

Learning $$p_\mathrm{B}$$ changes the optimization problem. With fixed $$p_\mathrm{B}$$, the shaped reward is fixed. With learned $$p_\mathrm{B}$$, the dense reward changes during training.

### Variational Inference

In variational terms, the forward policy is a distribution over trajectories, and the backward policy plus reward defines the unnormalized target path measure. Trajectory balance trains the forward path measure by regressing a log-ratio:

$$
\begin{aligned}
\Delta(\tau)&=\log Z_\theta+a(\tau),\\
a(\tau)&=\log p_\mathrm{F}(\tau)-R(x)\\
&\quad-\log p_\mathrm{B}(\tau\mid x).
\end{aligned}
$$

VarGrad, or the log-variance objective, removes the additive normalizer. To see why, hold the policies and the trajectory sampling distribution $$W$$ fixed. The expected squared residual is

$$
\operatorname{Var}_W[a]+(\mathbb E_W[a]+\log Z_\theta)^2.
$$

Minimizing over the scalar $$\log Z_\theta$$ removes the second term. The first term measures how much the implied log normalizer varies from one path to the next.

$$\mathcal L_\mathrm{LV}=\operatorname{Var}_{\tau\sim W}[a(\tau)].$$

Here $$W$$ is the trajectory sampling distribution used to estimate the loss. Malkin et al. show the close relation between GFlowNets and VI, including the expected-gradient connection between on-policy TB with an optimal normalizer and VarGrad for fixed backward policies (<span id="cite-malkin2023vi"></span>[Malkin et al., 2023](#ref-malkin2023vi)). Zimmermann et al. place forward and reverse path-space KL objectives in the same variational family (<span id="cite-zimmermann2022"></span>[Zimmermann et al., 2022](#ref-zimmermann2022)).

TB and log-variance are not the same scalar objective, and the equivalence does not automatically apply to gradients of a trainable backward policy.

### Continuous-Time Generative Models

The continuous-time analogue replaces products of transition probabilities with Radon-Nikodym derivatives between path measures. The log-variance loss becomes

$$\mathcal{L}_\mathrm{LV}(P, Q) = \operatorname{Var}_{\tau \sim W}\left[\log \frac{dP}{dQ}(\tau)\right],$$

where $$P$$ and $$Q$$ are forward and reverse path measures. Richter and Berner introduced this log-variance objective for learned diffusion samplers from unnormalized densities (<span id="cite-richter2024"></span>[Richter and Berner, 2024](#ref-richter2024)). Berner et al. later made the discrete-to-continuous connection explicit, showing how GFlowNet-style objectives converge to continuous-time path-measure objectives and PDE constraints under time refinement (<span id="cite-berner2026"></span>[Berner et al., 2026](#ref-berner2026)).

The same path-measure view connects GFlowNets to diffusion samplers and stochastic optimal control. Diffusion GFlow samplers and off-policy diffusion-sampler training treat continuous trajectories as the object being balanced (<span id="cite-zhang2024dgfs"></span>[Zhang et al., 2024](#ref-zhang2024dgfs); <span id="cite-sendera2024"></span>[Sendera et al., 2024](#ref-sendera2024)). Stochastic-control methods such as Adjoint Matching and Adjoint Sampling attack the same reward-weighted sampling problem through controlled SDEs and regression-style training objectives (<span id="cite-domingo2025"></span>[Domingo i Enrich et al., 2025](#ref-domingo2025); <span id="cite-havens2025"></span>[Havens et al., 2025](#ref-havens2025)).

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
