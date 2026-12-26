---
layout: post
title: "From Jarzynski's Equality to Diffusion Models"
date: 2026-03-14
last_updated: 2026-12-26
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

Here are two films of the same experiment. Beads jitter in a bowl, and the bowl slides to the right. One film is shown as it was recorded. The other was recorded with the bowl sliding to the left, and is shown backward. Which is which?

{% include animation.liquid path="assets/img/blog/pm_which_way.webp" still="assets/img/blog/pm_which_way-still.webp" alt="Two looping films side by side. In both, a translucent bowl holding small beads slides to the right. In film A the beads trail behind on the left wall. In film B they sit ahead on the right wall." caption="Film A and film B. Each bead moves randomly and independently of the others. One of the films is played backward." %}

You can probably tell. This post is about turning that judgment into a number. For any recorded path, we compare its probability under the forward process with its probability under the reversed one:

$$\ln \frac{\mathcal{P}_F[\text{path}]}{\mathcal{P}_R[\text{path}]}$$

Physicists studied this ratio in the 1990s, because it relates the work spent on a system to its free energy. Machine learning uses the same ratio. Annealed importance sampling (AIS) averages it to estimate a normalizing constant. A diffusion model is trained to make it disappear: noising is a film, generation is a second film, and training succeeds when nobody can tell the second one from the first played backward.

We start with the beads, derive the ratio in a few lines, and read off Jarzynski's equality, the second law, and Crooks' theorem. Then we follow the same ratio into diffusion models, learned samplers, and GFlowNets.

## Building Intuition: Which Way Is the Film Playing?

Film B is the one played backward. The clue is where the beads sit. When the bowl moves, the beads need time to respond, so they trail behind the bottom of the bowl. In film B they run ahead of it, as if they knew where the bowl was going. Played backward, a lag looks like foresight.

To turn the clue into a number, we need a precise bead. Let the bowl be a quadratic potential whose center $$\mathbf{c}(t)$$ moves a distance $$L$$ in time $$T$$, and let the bead slide downhill while being kicked by noise:

> **Bead in a moving bowl.** With $$U(\mathbf{x},t) = \frac{1}{2}\lVert\mathbf{x}-\mathbf{c}(t)\rVert^2$$ and inverse temperature $$\beta$$,
>
> $$d\mathbf{x} = -\nabla U(\mathbf{x},t)\,dt + \sqrt{2/\beta}\;d\mathbf{w}$$
>
> The bead starts in equilibrium, $$\mathbf{x}(0) \sim p_0 \propto e^{-\beta U(\cdot,0)}$$. The figures use $$\beta = 1$$ and $$L = 3$$.
{: .block-example }

### From films to distributions

How is a film related to a distribution that changes over time? There are two distributions to follow, and it helps to keep them apart.

- **The bowl sets a target.** If the bowl stopped at time $$t$$ and we waited, the beads would settle into $$p_t \propto e^{-\beta U(\cdot,t)}$$. Moving the bowl therefore moves a distribution, from $$p_0$$ to $$p_T$$.
- **The beads have their own distribution.** Freeze the film at time $$t$$. With many beads, the picture shows a density $$\rho_t$$. It chases the target but does not have to match it.

{% include animation.liquid path="assets/img/blog/pm_film_distributions.webp" still="assets/img/blog/pm_film_distributions-still.webp" alt="Films A and B with density curves below each. In film A the filled bead density starts on top of the dashed bowl density and falls behind it. In film B it starts ahead of the dashed curve and meets it at the end." caption="Each frame of a film is a distribution. The dashed curve \(p_t\) is where the beads would settle in the current bowl. The filled curve \(\rho_t\) is the exact density of the beads, and the dots are the beads in the picture. Film A starts at equilibrium and falls behind. Film B starts ahead and ends at equilibrium." %}

Both films show the same moving target. They differ in where the beads match it. Film A matches at the first frame, because we let the beads settle before moving the bowl. Film B matches at the last frame, because that is where its recording began.

So a film contains three levels of information:

| In the film | In mathematics |
|---|---|
| One bead, all frames | a path $$\mathbf{x}(t)$$ |
| All beads, one frame | a density $$\rho_t$$ |
| All beads, all frames | a path distribution $$\mathcal{P}$$ |

The symbols $$\mathcal{P}_F$$ and $$\mathcal{P}_R$$ stand for the last row: film A and film B with infinitely many beads. A path distribution determines the density at every frame. It also records how each bead gets from one frame to the next, which the densities alone do not tell us.

This is also how to read a diffusion model. Each frame of the noising film is a noisier version of the data distribution, from $$p_{\text{data}}$$ in the first frame to nearly Gaussian noise in the last.

### Speed gives the direction away

How far $$\rho_t$$ falls behind depends on how fast the bowl moves. Here are both path distributions at two speeds:

{% include figure.liquid loading="eager" path="assets/img/blog/pm_path_ensembles.svg" alt="Position against time for many bead paths. With a fast bowl, the mean forward path falls below the dashed bowl center and the mean reversed path rises above it. With a slow bowl, all three curves nearly coincide." class="img-fluid rounded" zoomable=true caption="Forward paths (teal) and reversed films (amber), with their exact means as thick lines. When the bowl moves fast, the means separate on either side of the bowl center. When it moves slowly, the two ensembles are almost the same." %}

If the bowl moves slowly, the beads stay close to equilibrium at every moment, and equilibrium has no arrow of time. If it moves fast, the beads are always catching up.

### Wasted work

Making the beads catch up has a cost, and the cost can be measured. Each time the bowl moves, it changes the energy of the bead sitting in it. The sum of these changes over a run is the **work** $$W$$. A trailing bead sits on the back wall, so moving the bowl lifts it, and the work is positive.

Not all work is wasted. If the bowl also ended up higher by $$h$$, every run would cost an extra $$h$$, even if we moved it very gently. We call the unavoidable part $$\Delta F$$. The rest, $$W - \Delta F$$, is **wasted work**: we pay it only because we move too fast for the beads to keep up. Our bowl changes position but not height or shape, so $$\Delta F = 0$$ and all of its work is wasted.

We can now attach a meter to each film and add up the wasted work as the film plays:

{% include animation.liquid path="assets/img/blog/pm_wasted_work.webp" still="assets/img/blog/pm_wasted_work-still.webp" alt="Films A and B with a running plot of wasted work below each. In film A the beads trail behind the bowl and the average wasted work climbs to about plus 3.3. In film B the beads run ahead and it sinks to about minus 3.7." caption="Wasted work read off each film as it plays. Thin lines are the 36 beads shown above, and the thick line is their average. In film A, the bowl keeps lifting beads that trail behind, so the meter climbs. In film B, the beads run ahead and the bowl moves in under them, so the meter sinks. A few beads mislead us: their lines end on the wrong side of zero." %}

Film B seems to give energy back: its wasted work is negative. A single bead can do this by luck, but it is rare for a real run, and that is why the film looks wrong. The real run behind film B did waste work. Playing it backward flips the sign.

So the final reading of the meter tells us which way the film is playing. In the next section we will see that this is exact. The reading, in units of $$1/\beta$$, *is* the evidence we asked for in the introduction:

$$\ln \frac{\mathcal{P}_F}{\mathcal{P}_R} = \beta\,(W - \Delta F)$$

A large positive value means the film is almost surely playing forward, a large negative value means backward, and zero means we cannot tell. If each film is equally likely to be the forward one, Bayes' rule turns the reading into a probability:

$$\Pr(\text{forward} \mid \text{path}) = \frac{1}{1 + e^{-\beta(W-\Delta F)}}$$

This is logistic regression with wasted work as the only feature. For our bead the average work can be computed exactly for $$\beta = 1$$:

$$\langle W \rangle = \frac{L^2}{T^2}\bigl(T - 1 + e^{-T}\bigr)$$

The fast bowl ($$T=1$$) costs $$3.31$$ on average, and a path with that much work is forward with probability $$0.96$$. The slow bowl ($$T=20$$) costs only $$0.43$$, and we are close to guessing.

## The Path Ratio

We now derive the ratio in discrete time, where a path is a list of states $$\mathbf{x}_0, \ldots, \mathbf{x}_K$$ and its probability is a product. The result holds for any sequence of distributions, not only for bowls.

### The setup

Take unnormalized densities $$\hat{p}_0, \ldots, \hat{p}_K$$ with normalizers $$Z_k$$, so that $$p_k = \hat{p}_k / Z_k$$. For the beads, $$\hat{p}_k = e^{-\beta U_k}$$, where $$U_k$$ is the bowl at step $$k$$. Draw $$\mathbf{x}_0 \sim p_0$$ and repeat two moves:

1. **Shift.** Replace $$\hat{p}_k$$ by $$\hat{p}_{k+1}$$ while the state stays at $$\mathbf{x}_k$$.
2. **Relax.** Draw $$\mathbf{x}_{k+1} \sim T_{k+1}(\cdot \mid \mathbf{x}_k)$$, where the kernel $$T_{k+1}$$ leaves $$p_{k+1}$$ invariant.

{% include figure.liquid loading="eager" path="assets/img/blog/pm_shift_relax.svg" alt="Three panels. A bead rests near the bottom of a parabola. The parabola shifts right and the bead is lifted vertically. The bead then slides down the new parabola along a wavy line." class="img-fluid rounded" zoomable=true caption="One step of the process. The shift moves the bowl under a fixed bead and changes its energy by the work \(U_{k+1}(\mathbf{x}_k) - U_k(\mathbf{x}_k)\). The relaxation moves the bead in a fixed bowl and exchanges heat with the surroundings." %}

This is the algorithm of AIS (<span id="cite-neal2001"></span>[Neal, 2001](#ref-neal2001)). It is also a time discretization of the bead, provided that the relaxation step keeps $$p_{k+1}$$ exactly invariant, for example through a Metropolis correction. Each relaxation may be short. Nothing requires the state to reach equilibrium.

The reversed process undoes the moves in the opposite order. It draws $$\mathbf{x}_K \sim p_K$$, relaxes, shifts back, and repeats. Its kernel $$\tilde{T}_{k}$$ is the time reversal of $$T_k$$ at equilibrium:

$$p_k(\mathbf{x})\,T_k(\mathbf{y}\mid\mathbf{x}) = p_k(\mathbf{y})\,\tilde{T}_k(\mathbf{x}\mid\mathbf{y})$$

In words, a movie of a system in equilibrium looks the same forward under $$T_k$$ and backward under $$\tilde{T}_k$$. When $$T_k$$ satisfies detailed balance, the two kernels are equal.

### Relaxation leaves no evidence of its own

The two path probabilities are

$$\begin{aligned}
\mathcal{P}_F &= p_0(\mathbf{x}_0)\prod_{k=0}^{K-1} T_{k+1}(\mathbf{x}_{k+1}\mid\mathbf{x}_k)\\
\mathcal{P}_R &= p_K(\mathbf{x}_K)\prod_{k=0}^{K-1} \tilde{T}_{k+1}(\mathbf{x}_{k}\mid\mathbf{x}_{k+1})
\end{aligned}$$

The reversal identity turns every ratio of kernels into a ratio of densities, so the kernels cancel:

$$\frac{\mathcal{P}_F}{\mathcal{P}_R} = \frac{p_0(\mathbf{x}_0)}{p_K(\mathbf{x}_K)}\prod_{k=0}^{K-1}\frac{p_{k+1}(\mathbf{x}_{k+1})}{p_{k+1}(\mathbf{x}_k)}$$

Now collect the terms at each state. The state $$\mathbf{x}_k$$ appears once in a numerator, under the density it relaxed in, and once in a denominator, under the next density. The final state cancels completely, which leaves

$$\frac{\mathcal{P}_F}{\mathcal{P}_R} = \prod_{k=0}^{K-1}\frac{p_{k}(\mathbf{x}_k)}{p_{k+1}(\mathbf{x}_k)}$$

Only the shifts remain. This is the main calculation of the post, and it agrees with the films: a bead relaxing in a fixed bowl at equilibrium gives no clue about direction, while moving the bowl does. Pulling out the normalizers gives the following.

> **Path ratio.** Let $$w = \prod_{k=0}^{K-1} \hat{p}_{k+1}(\mathbf{x}_k)/\hat{p}_k(\mathbf{x}_k)$$. Then
>
> $$\frac{\mathcal{P}_R}{\mathcal{P}_F} = \frac{w}{Z_K/Z_0}$$
{: .block-lemma }

The weight $$w$$ can be computed along the path, and the unknown normalizers enter only as one constant.

### In the language of physics

For $$\hat{p}_k = e^{-\beta U_k}$$, the logarithm of $$w$$ is a sum of energy changes at fixed state, which is the work from the previous section:

$$W = \sum_{k=0}^{K-1}\bigl[U_{k+1}(\mathbf{x}_k) - U_k(\mathbf{x}_k)\bigr], \qquad w = e^{-\beta W}$$

The logarithm of a normalizer also has a name, the **free energy** $$F_k = -\beta^{-1}\ln Z_k$$. A difference $$\Delta F = F_K - F_0$$ tells us, for example, how strongly a drug binds or which crystal form is stable. With these two definitions, the path ratio becomes $$\ln(\mathcal{P}_F/\mathcal{P}_R) = \beta(W-\Delta F)$$, as promised.

In physics, the wasted work $$W - \Delta F$$ is called the **dissipated work**. The path ratio says that dissipation and evidence for the direction of time are the same thing.

## Three Consequences

Write $$r = \mathcal{P}_F/\mathcal{P}_R$$ for the path ratio, so that $$\ln r = \beta(W-\Delta F)$$, and $$\langle\cdot\rangle_F$$ for an average over forward paths. Three laws of physics are three things we can do with $$r$$:

| Do this | Use this fact | Get this |
|---|---|---|
| Average $$1/r$$ | $$\mathcal{P}_R$$ sums to one | Jarzynski: $$\langle e^{-\beta W}\rangle_F = e^{-\beta\Delta F}$$ |
| Average $$\ln r$$ | a KL is never negative | Second law: $$\langle W\rangle_F \ge \Delta F$$ |
| Group paths by $$W$$ | $$r$$ depends only on $$W$$ | Crooks: $$\frac{P_F(W)}{P_R(-W)} = e^{\beta(W-\Delta F)}$$ |

We take them one at a time.

### Average the ratio: Jarzynski's equality

Averaging $$\mathcal{P}_R/\mathcal{P}_F$$ over forward paths gives the total probability of $$\mathcal{P}_R$$, which is one. Therefore the average weight is the ratio of normalizers:

> **AIS and Jarzynski's equality.**
>
> $$\langle w \rangle_F = \frac{Z_K}{Z_0} \quad\Longleftrightarrow\quad \langle e^{-\beta W}\rangle_F = e^{-\beta \Delta F}$$
{: .block-lemma }

The right side is due to <span id="cite-jarzynski1997"></span>[Jarzynski (1997)](#ref-jarzynski1997). It is surprising as physics: a property of equilibrium comes out of runs that may be arbitrarily far from equilibrium. We need an exact draw from $$p_0$$, invariant kernels, and a forward process that can reach every path the reversed one can. We do not need slow motion.

The weights also repair the lag. The last frame of film A shows $$\rho_T$$, not the target $$p_T$$. If each bead counts in proportion to its weight $$w$$, the last frame becomes an exact picture of $$p_T$$, because reweighting $$\mathcal{P}_F$$ by $$w$$ gives $$\mathcal{P}_R$$, and film B does end at the target.

### Average the logarithm: the second law and the ELBO

Averaging $$\ln(\mathcal{P}_F/\mathcal{P}_R)$$ instead gives a KL divergence, which cannot be negative:

$$\beta\bigl(\langle W\rangle_F - \Delta F\bigr) = \mathrm{KL}(\mathcal{P}_F\,\Vert\,\mathcal{P}_R) \ge 0$$

This is the second law of thermodynamics, $$\langle W\rangle_F \ge \Delta F$$, with an exact expression for the gap. In the notation of AIS, the same line reads

$$\ln\frac{Z_K}{Z_0} - \langle \ln w\rangle_F = \mathrm{KL}(\mathcal{P}_F\,\Vert\,\mathcal{P}_R)$$

Here $$\langle\ln w\rangle_F$$ is an evidence lower bound (ELBO), and its gap is the average evidence that gives away the direction of the film. The fast bowl has a gap of $$3.31$$ nats and the slow one $$0.43$$.

### Sort paths by work: Crooks' theorem

The ratio depends on the path only through $$W$$. We can therefore group all paths with the same work. Playing a path backward flips the sign of its work, so the distribution of work in the reversed experiment satisfies (<span id="cite-crooks1999"></span>[Crooks, 1999](#ref-crooks1999))

> **Crooks' fluctuation theorem.**
>
> $$\frac{P_F(W)}{P_R(-W)} = e^{\beta(W-\Delta F)}$$
{: .block-lemma }

The two distributions cross exactly at $$W = \Delta F$$, where the film gives no hint about its direction.

{% include figure.liquid loading="eager" path="assets/img/blog/pm_work_distributions.svg" alt="Two panels of bell-shaped work distributions, forward in teal and reversed in amber. For the fast bowl they are wide and far apart. For the slow bowl they are narrow and mostly overlap. In both panels they cross at the free-energy difference." class="img-fluid rounded" zoomable=true caption="Work distributions for the bead. Histograms are simulations and curves are the exact Gaussians. The two always cross at \(\Delta F\). Moving slowly brings them together." %}

### Why unbiased does not mean easy

Jarzynski's equality is exact, but the average can be dominated by runs we almost never see. Crooks' theorem shows which ones. Multiplying $$P_F(W)$$ by the normalized weight $$e^{-\beta(W-\Delta F)}$$ gives $$P_R(-W)$$, the amber curve. The runs that carry the average are the forward runs that look like typical reversed films. For the fast bowl, only about one run in 200 does at least that well.

The extreme case is $$K=1$$: a single shift with no relaxation. The weight is then $$\hat{p}_1(\mathbf{x}_0)/\hat{p}_0(\mathbf{x}_0)$$, and the equality becomes ordinary importance sampling, known in physics as free energy perturbation (<span id="cite-zwanzig1954"></span>[Zwanzig, 1954](#ref-zwanzig1954)). Samples from $$p_0$$ must land where $$p_1$$ has its mass, and in high dimension they rarely do. Intermediate distributions help because each shift is small and the relaxations in between let the state follow.

There are three ways to do better. We can move slowly, which costs time. We can record both films and find where the work distributions cross. The best way to do so amounts to the logistic regression from earlier, with $$\Delta F$$ as the unknown bias (<span id="cite-shirts2003"></span>[Shirts et al., 2003](#ref-shirts2003)). Or we can change the dynamics so that the films agree, which is where learning comes in.

## Diffusion Models: Learning the Reversed Film

So far both processes were given and we measured the ratio. In a diffusion model, only one process is given. The forward process turns data into noise,

$$d\mathbf{x} = \mathbf{f}(\mathbf{x},t)\,dt + g(t)\,d\mathbf{w}, \qquad \mathbf{x}(0)\sim p_0 = p_{\text{data}}$$

and we *learn* a second process that starts from noise and runs from $$t=T$$ to $$t=0$$. The goal is that its film, played backward, cannot be told from the noising film.

### Two reverse processes to compare

The noising film can itself be generated backward. Starting from $$\mathbf{x}(T)\sim p_T$$, the reverse-time SDE takes steps

$$\mathbf{x}_{t-\Delta t} = \mathbf{x}_t - \bigl[\mathbf{f} - g^2\nabla\ln p_t(\mathbf{x}_t)\bigr]\Delta t + g\sqrt{\Delta t}\,\mathbf{z}$$

The [Fokker-Planck post](/blog/2026/fokker-planck-equation/) showed that this process has the right density at every time. A stronger statement holds: it has the same distribution over whole paths as the noising process, $$\mathcal{P}_F$$ (<span id="cite-anderson1982"></span>[Anderson, 1982](#ref-anderson1982)).

The model $$\mathcal{P}_\theta$$ makes two replacements. It starts from a simple prior $$\pi$$ instead of $$p_T$$, and it uses a network $$\mathbf{s}_\theta(\mathbf{x},t)$$ instead of the score $$\nabla\ln p_t$$. Everything else is the same.

### The path KL is score matching

Both processes take Gaussian steps with the same variance $$g^2\Delta t$$, and their means differ by $$g^2(\nabla\ln p_t - \mathbf{s}_\theta)\,\Delta t$$. The KL divergence between two such Gaussians is the squared distance of the means divided by twice the variance:

$$\frac{\lVert g^2(\nabla\ln p_t - \mathbf{s}_\theta)\,\Delta t\rVert^2}{2g^2\Delta t} = \frac{g^2}{2}\,\lVert\nabla\ln p_t-\mathbf{s}_\theta\rVert^2\,\Delta t$$

One power of $$\Delta t$$ survives, so summing over steps gives an integral. The starting points add one more term.

> **Path KL of a diffusion model.**
>
> $$\begin{aligned}
> \mathrm{KL}(\mathcal{P}_F\,\Vert\,\mathcal{P}_\theta) ={}& \mathrm{KL}(p_T\,\Vert\,\pi)\\
> &+ \int_0^T \frac{g^2}{2}\,\mathbb{E}_{p_t}\lVert\nabla\ln p_t-\mathbf{s}_\theta\rVert^2\,dt
> \end{aligned}$$
{: .block-lemma }

The integral is a score matching loss. In continuous time, this comparison of two drifts is known as Girsanov's theorem, and it needs the usual regularity conditions. The path KL also controls what we care about in the end. Looking at only the last frame of the film cannot make two processes easier to tell apart, so

$$\mathrm{KL}(p_{\text{data}}\,\Vert\,p_\theta) \le \mathrm{KL}(\mathcal{P}_F\,\Vert\,\mathcal{P}_\theta)$$

This is how a regression on scores becomes a bound on the likelihood (<span id="cite-songml2021"></span>[Song et al., 2021](#ref-songml2021)).

{% include animation.liquid path="assets/img/blog/pm_diffusion_films.webp" still="assets/img/blog/pm_diffusion_films-still.webp" alt="Three looping panels in which a cloud of Gaussian noise gathers into a two-armed spiral. The first two panels end in the same sharp spiral. The third ends in a blurred, thick spiral." caption="Left: a noising film played backward. Middle: samples generated from noise with the exact score. Right: samples generated with the score of a blurred spiral, as if the network could not resolve the arms. The first two films have the same path distribution up to the small mismatch at the noisy end. The third does not, and the path KL measures by how much." %}

Two remarks connect this to practice. The true score is unknown, but denoising score matching replaces it with the score of $$p(\mathbf{x}_t\mid\mathbf{x}_0)$$, which changes the loss only by a constant. Also, the bound requires the weight $$g^2/2$$. The simplified loss of DDPM (<span id="cite-ho2020"></span>[Ho et al., 2020](#ref-ho2020)) uses a different weight over time. It has the same ideal solution, but it is no longer this KL.

### Where the weight went

The ELBO of a diffusion model is the ELBO from the previous section. Fix a data point $$\mathbf{x}_0$$ and define the weight

$$w = \frac{\mathcal{P}_\theta(\mathbf{x}_0,\ldots,\mathbf{x}_K)}{\mathcal{P}_F(\mathbf{x}_1,\ldots,\mathbf{x}_K\mid\mathbf{x}_0)}$$

Its average over noising paths is the model likelihood $$p_\theta(\mathbf{x}_0)$$, just as the average of $$e^{-\beta W}$$ was a ratio of normalizers. The average of $$\ln w$$ is a lower bound on $$\ln p_\theta(\mathbf{x}_0)$$, just as the average work was a bound on $$\Delta F$$. The roles line up as follows:

| | Beads and AIS | Diffusion model |
|---|---|---|
| Forward | moving bowl | noising |
| Reverse | bowl moved back | learned |
| $$\langle w\rangle$$ | $$Z_K/Z_0$$ | $$p_\theta(\mathbf{x}_0)$$ |
| $$\langle \ln w\rangle$$ | $$-\beta\langle W\rangle$$ | ELBO |
| Gap | dissipated work | path KL given $$\mathbf{x}_0$$ |

The analogy has a limit. In a diffusion model, $$-\ln w$$ is not the work done by any physical protocol. The two fields share the ratio and what follows from it, not the thermodynamics.

## Learning Both Films: Samplers and GFlowNets

Suppose now that we have no data, only an unnormalized density $$\hat{p}_K$$ to sample from. This is the setting of AIS, and of molecular simulation. We can again learn, but this time we may also change the forward process.

### Carrying the beads

The beads lag because only the noise and the slope of the bowl move them. What if we also push each bead with the velocity of the bowl?

{% include animation.liquid path="assets/img/blog/pm_escorted.webp" still="assets/img/blog/pm_escorted-still.webp" alt="Two looping films of a bowl sliding right. On the left, the beads trail behind the bottom of the bowl. On the right, the beads stay centered in the bowl as it moves." caption="The same bowl and the same speed, without and with a push. On the right, every bead receives the extra drift \(\mathbf{u} = \dot{\mathbf{c}}\). The beads stay in equilibrium with the moving bowl, every run has the same weight, and the film has no visible direction relative to the bowl." %}

The right film moves as fast as the left one, yet it dissipates nothing. This idea is known in physics as *escorted* simulation (<span id="cite-vaikuntanathan2008"></span>[Vaikuntanathan and Jarzynski, 2008](#ref-vaikuntanathan2008)). For a general sequence of densities $$\pi_t = \hat{\pi}_t/Z_t$$, we do not know the right push, but we can learn it. Controlled Monte Carlo Diffusions (<span id="cite-vargas2024"></span>[Vargas et al., 2024](#ref-vargas2024)) adds a control $$\mathbf{u}_\theta$$ to the forward process,

$$d\mathbf{x} = \bigl[\nabla\ln\pi_t + \mathbf{u}_\theta\bigr]dt + \sqrt{2}\,d\mathbf{w}$$

and the matching one to the reversed process, and trains both so that $$\mathcal{P}_F = \mathcal{P}_R$$. The weight along a path becomes

$$\ln w = \int_0^T \bigl[\partial_t\ln\hat{\pi}_t + \mathbf{u}\cdot\nabla\ln\pi_t + \nabla\cdot\mathbf{u}\bigr]dt$$

The first term is the work, and the other two are the correction for being pushed. If $$\mathbf{u}$$ transports the densities exactly, the continuity equation $$\partial_t\pi_t = -\nabla\cdot(\pi_t\mathbf{u})$$ makes the integrand equal to $$\partial_t\ln Z_t$$. The weight is then the same for every path, and a single run gives $$Z_T/Z_0$$. If $$\mathbf{u}$$ is imperfect, $$w$$ still has the right average, so errors in learning cost variance and not bias (up to the time discretization).

### Three ways to make the films agree

What loss should we train with? All of the common choices act on the log ratio $$\ln(\mathcal{P}_F/\mathcal{P}_R)$$, which we know up to the constant $$\ln Z$$:

- **Its mean** is the KL divergence. The unknown constant does not affect the gradient, but the average must be taken over paths from the current forward process.
- **Its variance** is zero exactly when the ratio is constant, which means the two processes agree. The constant drops out, and the paths may come from any process that covers the relevant ones, including a replay buffer.
- **Its square**, with the constant replaced by a learned scalar $$Z_\theta$$, is the trajectory balance loss of GFlowNets.

Our group used the second option for [transition path sampling](https://openreview.net/forum?id=WQV9kB1qSU) (<span id="cite-seong2025"></span>[Seong et al., 2025](#ref-seong2025)). There the target is itself a distribution over paths: molecular dynamics started in one state and conditioned on ending in another. Such paths are too rare to wait for, so we learn a bias force that produces them. Because the loss works with paths from any source, we can reuse the few good ones.

GFlowNets (<span id="cite-bengio2021"></span>[Bengio et al., 2021](#ref-bengio2021)) carry the idea to discrete objects such as molecular graphs. A forward policy $$P_F$$ builds an object step by step, a backward policy $$P_B$$ takes it apart, and the target is a reward $$R(\mathbf{x})$$ in place of $$\hat{p}_K$$. Trajectory balance (<span id="cite-malkin2022"></span>[Malkin et al., 2022](#ref-malkin2022)) is

$$\left(\ln\frac{Z_\theta\prod_k P_F(\mathbf{x}_{k+1}\mid\mathbf{x}_k)}{R(\mathbf{x}_K)\prod_k P_B(\mathbf{x}_k\mid\mathbf{x}_{k+1})}\right)^2$$

Inside the logarithm is the path ratio once more. The reversed film starts from an object drawn in proportion to its reward and takes it apart. When the loss is zero for all paths, the forward policy is that film played backward, so it builds objects in proportion to their reward.

## Conclusion

Record a random process, play it backward, and ask how easily the two can be told apart. For a driven physical system, the answer is the dissipated work. Its exponential average gives Jarzynski's equality, its mean gives the second law, and its distribution gives Crooks' theorem. For a diffusion model, the answer is the score matching loss. Physics is handed both films and measures the difference. Generative modeling adjusts one film, or both, until there is no difference left.

## Appendix: The Ratio in Continuous Time

The main text used discrete steps. Here we take the limit for two general diffusions with the same noise $$\sigma$$. The forward process has drift $$\mathbf{a}$$ and starts from $$\mu$$. The reversed process starts from $$\nu$$ at time $$T$$ and steps backward with drift $$\mathbf{b}$$:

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

The arrows matter. The first integral evaluates $$\mathbf{a}$$ at the left end of each step (an [Itô integral](/blog/2026/fokker-planck-equation/#ito-calculus)), and the second evaluates $$\mathbf{b}$$ at the right end.

**Recovering work.** For the bead, $$\sigma^2 = 2/\beta$$ and $$\mathbf{a} = -\nabla U$$. The reversed bead also slides downhill, but backward in time, so $$\mathbf{b} = +\nabla U$$. The squared terms cancel. The two integrals average the left-end and right-end rules, which is the Stratonovich integral $$\circ$$:

$$-\frac{\beta}{2}\int_0^T\nabla U\cdot\bigl(\overrightarrow{d\mathbf{x}}+\overleftarrow{d\mathbf{x}}\bigr) = -\beta\int_0^T\nabla U\circ d\mathbf{x}$$

Stratonovich integrals obey the ordinary chain rule, $$dU = \partial_tU\,dt + \nabla U\circ d\mathbf{x}$$. With $$W = \int_0^T\partial_tU\,dt$$ and $$\Delta U = U_T(\mathbf{x}_T)-U_0(\mathbf{x}_0)$$, the integral equals $$-\beta(\Delta U - W)$$. The equilibrium endpoints contribute $$\beta(\Delta U-\Delta F)$$. Adding the two gives

$$\ln\frac{d\mathcal{P}_F}{d\mathcal{P}_R} = \beta(W-\Delta F)$$

The integral $$\int\nabla U\circ d\mathbf{x}$$ is the heat absorbed by the bead, so the chain rule here is the first law of thermodynamics.

**When the films agree.** The ratio is one on every path exactly when $$\nu$$ is the final density of the forward process and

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
