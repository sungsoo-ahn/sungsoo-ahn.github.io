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

## Splitting the weight backward

Let $$s_0$$ be the starting state and $$x$$ a finished object. Each step adds a piece, so we can represent all possible constructions by a directed acyclic graph. A state records what we have built so far. If two orders of adding pieces give the same partial object, the paths can merge.

A forward policy $$P_F(s'\mid s)$$ assigns probabilities to the children of $$s$$. For a path $$\tau=(s_0,\ldots,s_n=x)$$, multiply these probabilities to get $$P_F(\tau)$$. To compute the probability of $$x$$ we would have to sum over every path ending there. Even a set of ten distinct elements can be assembled in $$10!=3{,}628{,}800$$ orders.

It is much easier to answer a question in the opposite direction. Given the finished set, which element might we have added last? A **backward policy** $$P_B(s\mid s')$$ chooses a parent. For the set, we could remove one element uniformly at each step. For the middle object in our graph, we tossed a fair coin between A and B.

Write $$P_B(\tau\mid x)$$ for the product of these reverse probabilities. Assume a finite graph with a unique source, and that following parents always takes us there. Then

$$
\sum_{\tau\to x} P_B(\tau\mid x)=1.
$$

This is where we save the work of counting paths. Whatever choices we make on the way back, we distribute exactly one unit of probability among the histories of $$x$$.

## Trajectory balance

Let $$w(x)>0$$ be the weight of an object. If a model supplies a log reward $$R(x)$$, we use $$w(x)=\exp R(x)$$. The numbers 4, 2, and 1 in our example are already weights.

We want the probability of each forward path to be proportional to the share of the weight it received on the way back. With a single unknown constant $$Z>0$$, this gives **trajectory balance** (<span id="cite-malkin2022"></span>[Malkin et al., 2022](#ref-malkin2022)),

$$
Z P_F(\tau)=w(x)P_B(\tau\mid x).
$$

Sum over the paths to one object. The right side collapses to $$w(x)$$ by the previous identity. The left side becomes $$Zp_F(x)$$. Summing once more over objects gives $$Z=\sum_x w(x)$$, since the forward process finishes somewhere with probability one.

For example, the path through A to the middle object has forward probability $$(5/7)(1/5)=1/7$$. Its backward probability given that object is $$1/2$$. The two sides agree since $$7(1/7)=2(1/2)=1$$.

We need only one path to evaluate the error in this equation. For example, suppose we kept the old probability $$6/7$$ of taking A but used the new probability $$1/5$$ of going from A to the middle object. With $$Z=7$$, this path carries $$6/5$$ units instead of one. Its log error is $$\log(6/5)$$.

In training, we learn $$\log Z$$ along with the forward policy. For paths with positive probability in both directions, the loss is the square of the log error,

$$
\begin{aligned}
\delta(\tau)&=\log Z+\log P_F(\tau)\\
&\quad-\log w(x)-\log P_B(\tau\mid x),\\
\mathcal L_{\rm TB}(\tau)&=\delta(\tau)^2.
\end{aligned}
$$

Each log path probability is a sum of local log probabilities. We can evaluate the loss on a path saved earlier by recomputing those probabilities with the current model. This makes replay convenient. It also exposes a limitation of the proof. We used balance on *every* path. A small loss on a replay buffer says little about an entire branch the sampler has missed.

## How local can we make the comparison?

At A, five units arrive and five leave. Call this amount the state flow $$F(A)$$. The edge from A to the middle object carries one unit, which we can compute from either end as $$5(1/5)=2(1/2)$$. In general, **detailed balance** asks for

$$
F(s)P_F(s'\mid s)=F(s')P_B(s\mid s').
$$

Set $$F(s_0)=Z$$ and $$F(x)=w(x)$$ at the boundaries. Multiply the equations along a path. Every intermediate flow occurs once on either side and cancels, leaving exactly trajectory balance (<span id="cite-bengio2023"></span>[Bengio et al., 2023](#ref-bengio2023)).

Stop the multiplication partway through and the flows at the two ends of the segment remain. This gives subtrajectory balance (<span id="cite-madan2023"></span>[Madan et al., 2023](#ref-madan2023)). A short segment lets us assign an error to a few decisions, at the cost of predicting the flow at intermediate states. A complete path needs only the two boundary values.

There is another way to use the same arithmetic. If we predict edge flows directly, we can compare the sum of incoming flows at A with the sum of outgoing flows. This is the flow matching objective in a discrete GFlowNet. Dividing each outgoing flow by their sum recovers the forward policy.

## Why entropy alone counts paths

Suppose instead we maximize expected log reward plus the entropy of the forward path distribution. The optimum assigns each path probability proportional to its terminal weight. Indeed, if $$q(\tau)\propto w(x)$$, this objective equals a constant minus the KL divergence from $$P_F$$ to $$q$$. We are back to the biased answer $$4/9$$.

Add $$\log P_B(\tau\mid x)$$ to the reward and the target becomes

$$
q(\tau)=\frac{w(x)}{Z}P_B(\tau\mid x).
$$

For each of the two middle paths, the correction is $$-\log 2$$. Exponentiating halves its weight. This is how the backward policy enters the entropy-regularized control view (<span id="cite-tiapkin2024"></span>[Tiapkin et al., 2024](#ref-tiapkin2024)). For a fixed backward policy, the same normalized path target also gives a variational inference problem (<span id="cite-malkin2023vi"></span>[Malkin et al., 2023](#ref-malkin2023vi)). Different losses can share this target while weighting errors on rarely visited paths quite differently.

We can check the result without fitting a model. Give three quarters of the middle object's weight to A and one quarter to B. The two routes now carry 1.5 and 0.5 units. The probability of taking A rises to $$5.5/7$$, but the middle object still gets $$2/7$$. **The distribution over construction histories changed. The distribution over objects stayed fixed.**

## References

- <span id="ref-bengio2021"></span>E. Bengio, M. Jain, M. Korablyov, D. Precup, and Y. Bengio, "Flow network based generative models for non-iterative diverse candidate generation," *NeurIPS*, 2021. [NeurIPS](https://proceedings.neurips.cc/paper/2021/hash/e614f646836aaed9f89ce58e837e2310-Abstract.html). <a href="#cite-bengio2021" class="reversefootnote" role="doc-backlink">↩</a>
- <span id="ref-malkin2022"></span>N. Malkin, M. Jain, E. Bengio, C. Sun, and Y. Bengio, "Trajectory balance: Improved credit assignment in GFlowNets," *NeurIPS*, 2022. [NeurIPS](https://proceedings.neurips.cc/paper_files/paper/2022/hash/27b51baca8377a0cf109f6ecc15a0f70-Abstract-Conference.html). <a href="#cite-malkin2022" class="reversefootnote" role="doc-backlink">↩</a>
- <span id="ref-bengio2023"></span>Y. Bengio, S. Lahlou, T. Deleu, E. J. Hu, M. Tiwari, and E. Bengio, "GFlowNet Foundations," *JMLR*, 2023. [JMLR](https://jmlr.org/papers/v24/22-0364.html). <a href="#cite-bengio2023" class="reversefootnote" role="doc-backlink">↩</a>
- <span id="ref-madan2023"></span>K. Madan, J. Rector-Brooks, M. Korablyov, E. Bengio, M. Jain, A. Nica, T. Bosc, Y. Bengio, and N. Malkin, "Learning GFlowNets from partial episodes for improved convergence and stability," *ICML*, 2023. [PMLR](https://proceedings.mlr.press/v202/madan23a.html). <a href="#cite-madan2023" class="reversefootnote" role="doc-backlink">↩</a>
- <span id="ref-malkin2023vi"></span>N. Malkin, S. Lahlou, T. Deleu, X. Ji, E. Hu, K. Everett, D. Zhang, and Y. Bengio, "GFlowNets and variational inference," *ICLR*, 2023. [arXiv](https://arxiv.org/abs/2210.00580). <a href="#cite-malkin2023vi" class="reversefootnote" role="doc-backlink">↩</a>
- <span id="ref-tiapkin2024"></span>D. Tiapkin, N. Morozov, A. Naumov, and D. P. Vetrov, "Generative Flow Networks as Entropy-Regularized RL," *AISTATS*, 2024. [PMLR](https://proceedings.mlr.press/v238/tiapkin24a.html). <a href="#cite-tiapkin2024" class="reversefootnote" role="doc-backlink">↩</a>
