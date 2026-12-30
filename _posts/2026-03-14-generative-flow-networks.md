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

## A second way to build the same object

Suppose we want to sample three objects with weights 4, 2, and 1. We could put seven tickets in a box, four labeled $$x_1$$, two labeled $$x_2$$, and one labeled $$x_3$$. Draw one ticket uniformly and we are done.

Now suppose we have to build the object one piece at a time. Our first choice takes us to A or B. From A we can finish at $$x_1$$ or $$x_2$$. From B we can only finish at $$x_3$$. How often should we choose A?

{% include figure.liquid loading="eager" path="assets/img/blog/gfn_tree.svg" alt="Six tickets pass through A and one passes through B." class="img-fluid mx-auto d-block" zoomable=true caption="Each ticket has only one route to its destination. The numbers on the branches count tickets. Divide each count by the total leaving its node to get a forward probability." %}

Six of the seven tickets require A. Once we get there, four of those six lead to $$x_1$$. Multiplying the two probabilities gives $$(6/7)(4/6)=4/7$$, as required.

Now add one edge. From B we can also finish at $$x_2$$. Nothing about the objects or their weights has changed. But if we give each *path* the weight of its final object, the four paths get weights 4, 2, 2, and 1. We would sample $$x_2$$ with probability $$4/9$$ instead of $$2/7$$. We have inadvertently rewarded it for being easy to build in more than one way.

{% include figure.liquid loading="eager" path="assets/img/blog/gfn_seven.svg" alt="Seven units split into five at A and two at B. Each sends one unit to the middle object." class="img-fluid mx-auto d-block" zoomable=true caption="Read from left to right. Line widths show flow. The two routes to the middle object carry one ticket each. The numbers at the right count tickets arriving at each object." %}

Give one of the two middle tickets to each route. Now five tickets go through A and two through B. At A we choose the middle object with probability $$1/5$$, and at B with probability $$1/2$$. Adding the two ways of reaching it gives

$$
p(x_2)=\frac57\frac15+\frac27\frac12=\frac27.
$$

This is the idea behind a **generative flow network**, or GFlowNet (<span id="cite-bengio2021"></span>[Bengio et al., 2021](#ref-bengio2021)). It learns local choices that deliver the right total probability to each object. In a large problem we may be able to score a single finished object cheaply while having no hope of listing all the tickets.

Suppose you want to generate a molecule that binds to a target protein. You have a reward function $$R(x)$$ that scores how well molecule $$x$$ binds. The standard RL approach maximizes expected reward, but that tends to converge to one high-reward molecule and ignore other good candidates.

In scientific discovery, diversity is essential. Proxy reward functions are imprecise; the top-scoring molecule under the proxy may fail experimentally. The safer strategy is to cast a wide net: generate many diverse candidates that score well, then filter them in the lab.

Here $$R(x)$$ denotes a **log reward**, so the positive target weight is $$w(x)=\exp R(x)$$. Log rewards 4 and 2 give a probability ratio $$e^4/e^2\approx 7.4$$. This differs from assigning positive weights 4 and 2, which gives a ratio of 2. The distinction matters in the worked examples above.

## Part I: The Goal

### Sampling from Energy-Based Distributions

GFlowNet is a generative framework for sampling combinatorial objects from an energy-based (Boltzmann) distribution:

> **Target distribution.** The goal is to learn a policy $$p_\theta(x)$$ that approximates
>
> $$\begin{aligned}p^*(x)&=\frac{\exp R(x)}{Z},\\ Z&=\sum_{x\in\mathcal X}\exp R(x).\end{aligned}$$
>
> where $$R(x)$$ is the log reward (or negative energy), $$\mathcal{X}$$ is a finite set of objects, and $$Z$$ is the partition function — a normalizing constant that ensures the probabilities sum to one.
{: .block-definition }

We can evaluate $$R(x)$$ for any given object $$x$$, for example by running a docking simulation, but we cannot enumerate all objects to compute $$Z$$. Unlike VAEs or diffusion models, the model learns directly from the reward function, not from a dataset of samples from $$p^*(x)$$.

### Amortized Sampling

MCMC methods such as Metropolis-Hastings, Langevin dynamics, and HMC can sample from $$p^*(x)$$ without knowing $$Z$$, but each run produces a single correlated chain of samples. When we need repeated samples from the same distribution, or from many related distributions, rerunning MCMC from scratch is wasteful.

GFlowNets amortize sampling by training a forward policy that constructs a fresh object through a sequence of decisions. Each decision usually requires a network evaluation; it is not a single forward pass for the whole object. Independent construction trajectories can be batched, and the training cost can pay off when many samples from the same target are needed.

Unlike an MCMC chain, the learned policy does not automatically preserve the target distribution. Its sampling accuracy depends on training, exploration, and model capacity.

### Why Not RL?

In the ticket example, an unregularized reward maximizer can always choose the four-ticket object. That is optimal for expected reward. It would also give us the wrong answer if we used those samples to estimate an expectation under the seven-ticket distribution.

Maximum entropy RL comes closer — it augments the reward with an entropy bonus that encourages the policy to spread probability mass across trajectories. GFlowNets turn out to be equivalent to MaxEnt RL with a specific reward shaping, but they target a distribution over terminal *objects* rather than trajectories. We derive the correction in Part V.

## Part II: GFlowNet Basics

### DAG of States

GFlowNets construct objects step by step, like assembling a molecule atom by atom. The construction process is represented as a directed acyclic graph (DAG): a graph with directed edges and no cycles, so every path eventually terminates. The DAG has three types of nodes:

- A single initial state $$s_0$$, such as an empty molecule.
- **Intermediate states** represent partially constructed objects (e.g., a molecule with some atoms added).
- **Terminal states** $$x \in \mathcal{X}$$ are the completed objects.

Each edge $$(s_{t-1}, s_t)$$ in the DAG represents an action, such as adding an atom, appending an amino acid, or placing a node. Multiple trajectories can lead to the same terminal object $$x$$, because different construction orders can produce the same result.

{% include figure.liquid loading="eager" path="assets/img/blog/gflownet/fig_dag_molecules.png" alt="A directed acyclic graph builds different molecules by adding fragments to intermediate structures." class="img-fluid rounded z-depth-1" zoomable=true caption="A DAG for molecule construction. Each node is a partially built molecule; each edge adds a fragment. Terminal states (large circles) are completed molecules. Redrawn from Bengio et al., <a href='https://jmlr.org/papers/v24/22-0364.html'>GFlowNet Foundations</a> (Figure 2b)." %}

{% include figure.liquid loading="eager" path="assets/img/blog/gflownet/fig_dag_abstract.png" alt="An initial state branches through intermediate states to several terminal states." class="img-fluid rounded z-depth-1" zoomable=true caption="Abstract view of the same structure. The blue node is the initial state \(s_0\); pink nodes are terminal states \(x \in \mathcal{X}\). Intermediate white nodes are partially constructed objects." %}

### Forward Policy

The forward policy $$p_\mathrm{F}(s_t \mid s_{t-1})$$ is a learned distribution over next states given the current state — a neural network that looks at the current partial object and decides what to add next. A trajectory $$\tau = (s_0, s_1, \ldots, s_T = x)$$ is a complete path from the initial state to a terminal state. Its probability is the product of all transition probabilities along the path:

$$p_\mathrm{F}(\tau) = \prod_{t=1}^{T} p_\mathrm{F}(s_t \mid s_{t-1})$$

The probability of generating a specific object $$x$$ is the sum over all trajectories that end at $$x$$:

$$p_\mathrm{F}(x) = \sum_{\tau \in \mathcal{T}(x)} p_\mathrm{F}(\tau)$$

where $$\mathcal{T}(x)$$ is the set of all trajectories that terminate at $$x$$. For example, a molecule with three atoms A, B, C can be built as A→B→C or A→C→B or B→A→C, and so on — all producing the same molecule $$x$$. The total probability of generating $$x$$ is the sum over all these construction orders.

{% include figure.liquid loading="eager" path="assets/img/blog/gflownet/fig_forward_policy.png" alt="Highlighted arrows trace one forward construction path through the graph." class="img-fluid rounded z-depth-1" zoomable=true caption="The forward policy constructs objects step by step through a DAG. A trajectory (highlighted) is a path from the initial state to a terminal state. The probability of an object is the sum over all trajectories ending at it." %}

### The Key Difficulty

We want $$p_\mathrm{F}(x) \approx p^*(x)$$ for every object $$x$$, but computing $$p_\mathrm{F}(x)$$ requires summing over all trajectories $$\mathcal{T}(x)$$. For a molecule with 20 atoms, the number of construction orders can be astronomically large, making this sum intractable.

GFlowNets sidestep this by replacing object-level matching with trajectory-level matching. Instead of asking whether the probability of each object $$x$$ matches $$p^*(x)$$, we ask whether each trajectory under the forward policy matches a target trajectory distribution. If trajectory probabilities match, object probabilities match automatically: $$p_\mathrm{F}(x) = \sum_\tau p_\mathrm{F}(\tau)$$, so matching each trajectory also matches the sum.

### Backward Policy

To define a target distribution over trajectories, we need a way to decompose each terminal object $$x$$ into a trajectory. The backward policy $$p_\mathrm{B}(s_{t-1} \mid s_t)$$ does this: given a state, it assigns probabilities to its parent states in the DAG. Starting from a terminal state $$x$$ and repeatedly sampling parents, we trace a path back to the initial state $$s_0$$ — a trajectory in reverse.

For a set of ten distinct elements assembled in any order, a backward policy can remove one element uniformly at each step. Each of the $$10!$$ possible histories then has probability $$1/10!$$. For a general graph, the histories need not be equally likely. What matters is that their probabilities sum to one.

Write $$p_\mathrm{B}(\tau\mid x)$$ for the product of backward transition probabilities. On a finite DAG with a unique source, every sequence of parent choices ends there. Consequently,

$$
\sum_{\tau\in\mathcal T(x)}p_\mathrm{B}(\tau\mid x)=1.
$$

We can therefore define a normalized target over paths by first drawing an object and then drawing its history,

$$
q_\mathrm{B}(\tau)=\frac{w(x)}{Z}p_\mathrm{B}(\tau\mid x).
$$

{% include figure.liquid loading="eager" path="assets/img/blog/gflownet/fig_backward_policy.png" alt="Highlighted arrows retrace a terminal state toward the initial state under a backward policy." class="img-fluid rounded z-depth-1" zoomable=true caption="The backward policy decomposes a terminal state into a trajectory by reversing the construction. Training matches the forward and backward trajectory distributions, which implies matching the marginal distributions over objects." %}

### Two ways to divide the tickets

We can check the result without fitting a model. Give three quarters of the middle object's weight to A and one quarter to B. The two routes now carry 1.5 and 0.5 units. The probability of taking A rises to $$5.5/7$$, but the middle object still gets $$2/7$$. **The distribution over construction histories changed. The distribution over objects stayed fixed.**

The first and second branches A and B in the opening example are labeled $$s_1$$ and $$s_2$$ in the following diagrams. The tree has one history per object. Adding the second route to $$x_2$$ lets us choose the split. Here we return to the uniform backward policy.

{% include figure.liquid loading="eager" path="assets/img/blog/gflownet/fig_example_tree.svg" alt="A tree with terminal weights four, two, and one yields forward branch probabilities six-sevenths and one-seventh." class="img-fluid rounded z-depth-1" zoomable=true caption="Each terminal has one construction path, so all backward probabilities are one. Positive terminal weights \(w=\exp R\) of 4, 2, and 1 give the forward probabilities shown. These are weights, not log rewards. Redrawn for the worked example." %}

{% include figure.liquid loading="eager" path="assets/img/blog/gflownet/fig_example_shared.svg" alt="A graph with two paths to the middle terminal splits its weight between those paths." class="img-fluid rounded z-depth-1" zoomable=true caption="The middle terminal now has two parents. A uniform backward policy splits its weight 2 into two path weights of 1, giving the forward probabilities shown. The lower branch receives 2/7 instead of 1/7. Redrawn for the worked example." %}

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

{% include figure.liquid loading="eager" path="assets/img/blog/gflownet/fig_trajectory_balance.svg" alt="A table lists four paths, their backward flows, and forward probabilities, verifying trajectory balance with normalizer seven." class="img-fluid rounded z-depth-1" zoomable=true caption="Four construction paths carry backward flows 4, 1, 1, and 1. Multiplying each forward path probability by \(Z=7\) recovers its backward flow. The two paths to \(x_2\) together carry its terminal weight 2. Redrawn for the worked example." %}

### Detailed Balance (DB)

TB applies to entire trajectories, which can be long. The detailed balance objective (<span id="cite-bengio2023"></span>[Bengio et al., 2023](#ref-bengio2023); <span id="cite-deleu2022"></span>[Deleu et al., 2022](#ref-deleu2022)) breaks this into individual transitions, one edge at a time. The idea comes from detailed balance in Markov chain theory: in a reversible chain at equilibrium, probability flux along each edge must be equal in both directions.

> **Detailed Balance.** Write $$u=s_{t-1}$$ and $$v=s_t$$ for the two ends of an edge.
>
> $$\mathcal L_\mathrm{DB}(u,v)=\left(\log\frac{f_\theta(u)\,p_\mathrm{F}(v\mid u)}{f_\theta(v)\,p_\mathrm{B}(u\mid v)}\right)^2$$
>
> where $$f_\theta(s)$$ is a learned state flow — the total flow through state $$s$$. Boundary conditions: $$f_\theta(s_0) = Z_\theta$$ and $$f_\theta(x) = \exp R(x)$$ for terminal states.
{: .block-definition }

DB provides local credit assignment: each transition gets its own loss signal, so early transitions receive direct feedback rather than waiting for the terminal reward. The trade-off is that the model must learn the state flow function $$f_\theta(s)$$, an additional neural network that estimates how much total flow passes through each intermediate state.

On the edge from A to the middle object, the flow computed from either end is $$5(1/5)=2(1/2)$$. The next diagram illustrates a different edge with two units of flow.

{% include figure.liquid loading="eager" path="assets/img/blog/gflownet/fig_detailed_balance.svg" alt="Two states with flows five and two satisfy local balance using forward probability two-fifths and backward probability one." class="img-fluid rounded z-depth-1" zoomable=true caption="Detailed balance enforces flow consistency on one edge at a time. The product of state flow and transition probability must match in the forward and backward directions." %}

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

A computable loss is not an easy optimization problem. The policy, normalizer, and possibly backward policy must be learned together. Low loss on replayed paths says little about high-weight regions the sampler has never visited. Training needs adequate support and exploration as well as a useful balance objective.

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

A good GFlowNet achieves high reward *and* high diversity. A model that finds one excellent molecule and generates it repeatedly has failed; downstream experimental validation needs many distinct candidates.

For example, a sampler returning the three objects equally often covers every mode. Its probability of the rarest object is nevertheless $$1/3$$, more than twice the desired $$1/7$$.

## Part V: Connections to Existing Frameworks

GFlowNets sit at the intersection of maximum-entropy RL, variational inference, and path-space generative modeling. Their target differs from standard RL: standard RL usually wants a high-reward action sequence, while GFlowNets want a distribution over terminal objects, with probability proportional to $$\exp R(x)$$.

### Maximum-Entropy RL

Suppose we maximize expected log reward plus the entropy of the forward path distribution. The optimum assigns each path probability proportional to its terminal weight. Indeed, if $$q(\tau)\propto w(x)$$, this objective equals a constant minus the KL divergence from $$p_\mathrm{F}$$ to $$q$$. We are back to the biased answer $$4/9$$.

The uncorrected path distribution counts the middle object twice. With a uniform backward policy, each of its two paths receives an additive correction of $$-\log 2$$, halving its weight.

The RL connection becomes precise once the backward policy is fixed. The backward policy lifts the terminal target over objects into a target over complete trajectories:

$$q_\mathrm{B}(\tau) = \frac{\exp R(x)}{Z} \prod_{t=1}^{T} p_\mathrm{B}(s_{t-1} \mid s_t)$$

where $$\tau = (s_0, \ldots, s_T = x)$$. The forward policy should match this path distribution. Equivalently, the forward policy solves a maximum-entropy RL problem whose terminal reward is $$R(x)$$ and whose intermediate shaped reward is

$$r(s_{t-1}, s_t) = \log p_\mathrm{B}(s_{t-1} \mid s_t).$$

Backward-policy probabilities define the dense reward shaping over construction paths. Tiapkin et al. make this entropy-regularized RL equivalence explicit (<span id="cite-tiapkin2024"></span>[Tiapkin et al., 2024](#ref-tiapkin2024)), and Deleu et al. develop the same control view for multi-path discrete inference (<span id="cite-deleu2024control"></span>[Deleu et al., 2024](#ref-deleu2024control)).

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

## Closing

GFlowNets address a specific gap: amortized sampling from energy-based distributions over combinatorial objects when we have access to the energy function but no dataset. Train a constructive policy once, sample forever. The flow-matching objectives reduce what sounds like a hard RL problem to something closer to regression.

The caveat is validation. Proxy rewards, docking scores, and learned oracles are useful for method development, but they do not replace experimental feedback. GFlowNets are best viewed as a tool for the candidate-generation step, not as a full discovery pipeline.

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
