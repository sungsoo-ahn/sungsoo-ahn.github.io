---
post: 2026-03-14-path-measures-generative-models
status: approved 2026-12-31
---

# Outline: From Jarzynski's Equality to Diffusion Models

## Main point

The weight that corrects an annealed importance sampling (AIS) run and the work wasted by a physical process are the same quantity: the likelihood ratio between a process and its time reversal, which diffusion models and GFlowNets learn to control.

## Reader

An ML researcher who knows importance sampling and diffusion models, but no statistical mechanics.

## Opening

In machine learning, we often need the probability of a rare event, or samples from a distribution that we can only evaluate up to a constant. AIS handles both: it moves samples through a sequence of distributions and corrects each run with a weight, made of the ratio between the end and start densities and the ratio between the reversed and forward steps. Surprisingly, physics has the same formula: the first factor is the change in energy from start to end, the second is the heat exchanged on the way, and together they give the work, whose exponential average is the free energy difference between two states.

## Ending

Physics is given the two processes and reads the work off their ratio. Generative modeling asks the converse: how to choose or train the processes so that the ratio becomes one.

## Questions for the author

- Where should the story start? Proposed: AIS first (Introduction, Annealed Importance Sampling, From Weights to Work). Or: keep the current order under the new introduction (Introduction, Which Way Is the Film Playing?, The Free Energy Problem).
  Answer: AIS first, then physics and continuous time, moving the story towards the author's original post (site commit afdabc8).
- Which example should carry the AIS part? Proposed: the probability that a standard Gaussian exceeds 3, about 1 in 740, with the moving bowl taking over when physics enters. Or: the moving bowl throughout, which needs one example fewer but has a ratio of exactly one, so there is nothing to estimate.
  Answer: the Gaussian for AIS, then the bowl.

## Sections

### Introduction

- Needed because: this is the opening
- Gives the reader: AIS weights and physical work are the same quantity
- Used later by: Annealed Importance Sampling
- Figure: none

### Annealed Importance Sampling

- Needed because: the introduction claims that a weight can correct a run that never reaches its target
- Gives the reader: the weight, why it is exact, and its reading as a ratio of two path distributions
- Used later by: From Weights to Work

#### Why one jump is not enough

- Needed because: the reader's first idea is plain importance sampling
- Gives the reader: almost no sample lands where it counts, so we need intermediate distributions
- Used later by: The AIS setup
- Figure: samples from the Gaussian and the event above 3, in one jump and through intermediate distributions (replaces pm_bridge)

#### The AIS setup

- Needed because: we need a way to follow the sequence, and samples lag behind it
- Gives the reader: the forward chain and the weight recorded at each shift
- Used later by: The path measure ratio

#### Forward and reverse path measures

- Needed because: the last points alone are not samples from the target
- Gives the reader: two distributions over whole paths, one we can run and one that ends at the target
- Used later by: The path measure ratio

#### The path measure ratio

- Needed because: we want to correct one process by the other
- Gives the reader: the kernels cancel, and the ratio is the recorded weight up to the ratio of normalizers
- Used later by: The Path Ratio in Continuous Time

#### Unbiasedness of AIS

- Needed because: the ratio still has one unknown constant
- Gives the reader: the average weight is the ratio of normalizers, and weighted samples follow the target
- Used later by: Jarzynski's equality
- Figure: paths moving toward the event, with line width as weight, and the last points before and after weighting (new)

#### The ELBO and its gap

- Needed because: unbiased does not mean accurate
- Gives the reader: the gap is the KL between forward and reverse path measures
- Used later by: The second law

### From Weights to Work

- Needed because: the introduction promised that the same weight appears in physics
- Gives the reader: the log weight is minus the work, in units of temperature
- Used later by: The Path Ratio in Continuous Time

#### The weight is work

- Needed because: we need a system in which the distribution moves while samples follow
- Gives the reader: a bead in a bowl; shifts are work, relaxations are heat, and the two factors of the weight are energy change and heat
- Used later by: Recovering the work
- Figure: one shift and one relaxation of the bead (pm_shift_relax)

#### Comparing two states

- Needed because: the ratio of normalizers has no physical meaning yet
- Gives the reader: free energy, and why its difference matters
- Used later by: Jarzynski's equality

### The Path Ratio in Continuous Time

- Needed because: a real bowl moves smoothly, and learned processes have no known invariant distribution (the author wants this emphasized in the main text)
- Gives the reader: a path measure ratio that only uses two drifts
- Used later by: Diffusion Models: Learning the Reverse Process

#### From chains to stochastic differential equations

- Needed because: we need the bead without steps
- Gives the reader: a single continuous path has no density, but a ratio of two path measures can exist
- Used later by: Two processes in the same direction: Girsanov's theorem

#### Two processes in the same direction: Girsanov's theorem

- Needed because: this is the simplest ratio in which the diverging terms cancel
- Gives the reader: the ratio of two drifts, and a KL that is a squared error between drifts
- Used later by: The path KL is score matching

#### Two processes in opposite directions

- Needed because: the second process of AIS runs backward
- Gives the reader: the forward-backward ratio
- Used later by: Recovering the work

#### When the ratio is one: Nelson's relation

- Needed because: we want to know which reverse process cannot be told apart from the forward one
- Gives the reader: the exact time reversal, and why the bowl moving back is a different process
- Used later by: Two reverse processes to compare

#### Recovering the work

- Needed because: the general ratio should agree with AIS for the bowl
- Gives the reader: work and heat as integrals, and the ratio as excess work
- Used later by: Non-Equilibrium Equalities
- Figure: log density and log ratio of simulated paths as the steps get smaller (new)

### Non-Equilibrium Equalities

- Needed because: both derivations gave one identity, and we have not said what it tells us
- Gives the reader: Jarzynski, the second law, Crooks, and the direction of time
- Used later by: Learning Both Processes: Samplers and GFlowNets

#### Jarzynski's equality

- Needed because: unbiasedness of AIS now has a physical reading
- Gives the reader: an equilibrium quantity from runs far from equilibrium
- Used later by: Sorting paths by work: Crooks' theorem

#### The second law

- Needed because: the ELBO gap now has a physical reading
- Gives the reader: the free energy difference is the work needed to change the distribution, and the rest is excess work
- Used later by: Effect of the speed of the bowl

#### Effect of the speed of the bowl

- Needed because: the second law says that all work of the bowl is excess, caused by the lag, and the lag depends on the speed
- Gives the reader: 3.31 and 0.43 nats for a fast and a slow bowl
- Used later by: Sorting paths by work: Crooks' theorem

#### Sorting paths by work: Crooks' theorem

- Needed because: averages do not say which runs carry the estimate
- Gives the reader: the runs that matter look like reversed films
- Used later by: Which way is the film playing?
- Figure: work distributions of the fast and slow bowl (pm_work_distributions)

#### Which way is the film playing?

- Needed because: the three equalities are about many runs, and the same ratio for a single run is what a classifier between the two processes needs
- Gives the reader: the film puzzle, frames and paths in plain words, and excess work as evidence
- Used later by: Learning Both Processes: Samplers and GFlowNets
- Figure: the two films, their distributions, the excess work of each, and their paths for a fast and a slow bowl (pm_which_way, pm_film_distributions, pm_excess_work, pm_path_ensembles)

### Diffusion Models: Learning the Reverse Process

- Needed because: so far both processes were given, but a generative model has to learn one
- Gives the reader: the KL between two reverse processes is a score matching loss, from Nelson's relation and Girsanov's theorem, without the film metaphor
- Used later by: Learning Both Processes: Samplers and GFlowNets
- Figure: generation with the exact and a blurred score (pm_diffusion_reverse)

#### Two reverse processes to compare

- Needed because: a KL is easier when both processes run from noise to data
- Gives the reader: the reverse-time SDE and the learned one
- Used later by: The path KL is score matching

#### The path KL is score matching

- Needed because: we want to know how much replacing the score changes the paths
- Gives the reader: the path KL as a score matching integral
- Used later by: Importance weights and the ELBO

#### Importance weights and the ELBO

- Needed because: diffusion models are usually introduced through an ELBO
- Gives the reader: it is the same bound as the second law
- Used later by: main point

### Learning Both Processes: Samplers and GFlowNets

- Needed because: Crooks' theorem showed that AIS fails when the two processes differ, so we change the dynamics
- Gives the reader: learned dynamics that waste less work (content unchanged)
- Used later by: main point

#### Carrying the beads

- Needed because: beads lag because nothing pushes them along with the bowl
- Gives the reader: a push that makes every run weigh the same
- Used later by: Objectives for matching path distributions
- Figure: the bowl with and without a push (pm_escorted)

#### Objectives for matching path distributions

- Needed because: the right push is usually unknown
- Gives the reader: KL, variance and trajectory balance as losses on one log ratio
- Used later by: ending

### Conclusion

- Needed because: the post has shown one ratio in three settings
- Gives the reader: the converse question that generative modeling asks
- Used later by: ending

## Terms

- work, heat: The weight is work

## Removed from the current post

- Building Intuition, Which Way Is the Film Playing? -> Which way is the film playing?
- From films to distributions -> Which way is the film playing?
- Effect of the speed of the protocol -> Effect of the speed of the bowl
- Wasted work -> The second law
- The Free Energy Problem -> Comparing two states
- The Path Ratio -> The path measure ratio
- The setup -> The AIS setup
- Computing the likelihood ratio -> The path measure ratio
- In the language of physics -> The weight is work
- Three Consequences -> Non-Equilibrium Equalities
- Average the ratio: Jarzynski's equality -> Jarzynski's equality
- Average the logarithm: the second law and the ELBO -> The second law
- Sort paths by work: Crooks' theorem -> Sorting paths by work: Crooks' theorem
- Why unbiased does not mean easy -> The ELBO and its gap
- Appendix, The Ratio in Continuous Time -> The Path Ratio in Continuous Time
- Diffusion Models, Learning the Reversed Film -> Diffusion Models: Learning the Reverse Process
- Learning Both Films, Samplers and GFlowNets -> Learning Both Processes: Samplers and GFlowNets
- pm_diffusion_films: redrawn as pm_diffusion_reverse without the film label
- equations in Introduction: the classifier's log ratio moved to the film section
- pm_bridge: replaced by the same comparison for the Gaussian example
- pm_wasted_work: redrawn as pm_excess_work, since the author found "wasted work" a poor name

## Accepted exceptions
