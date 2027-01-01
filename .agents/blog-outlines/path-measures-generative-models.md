---
post: 2026-03-14-path-measures-generative-models
status: approved 2027-01-01
---

# Outline: From Jarzynski's Equality to Diffusion Models

## Main point

The weight that corrects an annealed importance sampling (AIS) run and the excess work of a physical process are the same quantity: the likelihood ratio between a process and its time reversal, which diffusion models and GFlowNets learn to control.

## Reader

An ML researcher who knows importance sampling and diffusion models, but no statistical mechanics.

## Opening

A bead in a bowl settles into an equilibrium distribution. Moving the bowl traces out a path of probability distributions, and the bead follows it with a delay. Machine learning follows such paths on purpose, to sample from a distribution or to estimate its normalizer: AIS moves samples along the path and corrects their delay with a weight. For the bead, this weight is the exponential of minus the work, and its average gives Jarzynski's equality.

## Ending

Physics is given the two processes and reads the work off their ratio. Generative modeling asks the converse: how to choose or train the processes so that the ratio becomes one.

## Questions for the author

- Where should the story start after the introduction? Proposed: the bead, then the equalities, then AIS as the general case. Or: AIS first.
  Answer: "Start with bead, give AIS interpretation, then jarzynski." Everything is derived in discrete time first, and continuous time comes after all concepts are explained.
- Should the introduction keep opening with the machine learning problem and the AIS weight? Proposed: yes, since it says why an ML reader should care about a bead.
  Answer: "Start with the bead, associated path of probabilities, then AIS." The introduction follows the same order.

## Sections

### Introduction

- Needed because: this is the opening
- Gives the reader: AIS weights and physical work are the same quantity
- Used later by: A Bead in a Moving Bowl
- Figure: one bead in a moving bowl next to the path of distributions it follows (pm_intro_bead)

### A Bead in a Moving Bowl

- Needed because: the introduction claims that the weight is work, and a bead is the simplest system where we can watch both
- Gives the reader: the forward and the reverse process, work, and their ratio, all in discrete steps
- Used later by: Annealed Importance Sampling

#### Which way is the film playing?

- Needed because: samples lag behind a moving distribution, and we should see this before we measure it
- Gives the reader: the film puzzle, the two processes, and the two distributions in a frame (bowl and beads)
- Used later by: The path measure ratio
- Figure: the two films and their distributions (pm_which_way, pm_film_distributions)

#### Work and heat

- Needed because: comparing the films needs a description of one step
- Gives the reader: the bowl moves in steps; a shift costs work, a relaxation exchanges heat
- Used later by: The path measure ratio
- Figure: one shift and one relaxation (pm_shift_relax)

#### The path measure ratio

- Needed because: deciding which film a path comes from needs the ratio of two path measures
- Gives the reader: the bowl stands still during a relaxation, so the steps cancel and only the work and one constant remain
- Used later by: From the bead to any path of distributions

#### Comparing two states

- Needed because: the ratio has one constant left, which compares two normalizers
- Gives the reader: free energy, why its difference matters, and the ratio as excess work
- Used later by: Telling the films apart

#### Telling the films apart

- Needed because: the film puzzle is still open for a single bead
- Gives the reader: excess work as the evidence for the direction of time
- Used later by: Sorting paths by work: Crooks' theorem
- Figure: the excess work read off the films (pm_excess_work)

### Annealed Importance Sampling

- Needed because: nothing in the derivation used that the system is a bead
- Gives the reader: AIS is the same process with the same ratio, for any path of distributions
- Used later by: Non-Equilibrium Equalities

#### From the bead to any path of distributions

- Needed because: the introduction promised a tool for machine learning
- Gives the reader: each step of AIS next to its counterpart for the bead, and the log weight as minus the work
- Used later by: Jarzynski's equality

#### A small rare event

- Needed because: the bowl has a ratio of one, so there is nothing to estimate
- Gives the reader: an event of 1 in 740 as a bowl that changes its shape, and the work paid on the way
- Used later by: Jarzynski's equality
- Figure: the event in one jump and through a growing penalty (pm_ais_bridge)

### Non-Equilibrium Equalities

- Needed because: we have one ratio per path with one unknown constant, and have not used many runs
- Gives the reader: Jarzynski, the second law, and Crooks, each in physics and in AIS
- Used later by: The Path Ratio in Continuous Time

#### Jarzynski's equality

- Needed because: averaging the ratio isolates the unknown constant
- Gives the reader: unbiasedness of AIS and Jarzynski's equality are one statement, checked on the bowl and on the rare event
- Used later by: Sorting paths by work: Crooks' theorem
- Figure: weighted runs for the rare event (pm_ais_paths)

#### The second law

- Needed because: unbiased does not mean accurate
- Gives the reader: the average excess work is the gap of the ELBO and a KL divergence
- Used later by: Effect of the speed of the bowl

#### Effect of the speed of the bowl

- Needed because: the excess work comes from the lag, and we want to reduce it
- Gives the reader: a slower bowl means more intermediate distributions; 3.31 nats for 30 steps and 0.43 for 600
- Used later by: Sorting paths by work: Crooks' theorem
- Figure: paths of a fast and a slow bowl (pm_path_ensembles)

#### Sorting paths by work: Crooks' theorem

- Needed because: averages do not say which runs carry the estimate
- Gives the reader: the runs that matter look like reversed films, and they are rare when we move fast
- Used later by: Learning Both Processes: Samplers and GFlowNets
- Figure: work distributions for the fast and slow bowl (pm_work_distributions)

### The Path Ratio in Continuous Time

- Needed because: all steps so far needed a known invariant distribution, and a learned process has none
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

#### Recovering the work

- Needed because: the general ratio should agree with the discrete result for the bowl
- Gives the reader: work and heat as integrals, and the same excess work, so all equalities carry over
- Used later by: When the ratio is one: Nelson's relation
- Figure: work as an area, and the log ratio as the steps get smaller (pm_work_area, pm_refinement)

#### When the ratio is one: Nelson's relation

- Needed because: to change the dynamics so that both processes agree, we need to know when they do
- Gives the reader: the exact time reversal, and why the bowl moving back is a different process
- Used later by: Two reverse processes to compare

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

- work, heat: Work and heat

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
- From Weights to Work -> A Bead in a Moving Bowl
- equations in The path measure ratio: the same cancellation is now derived once, for the bead, with energies
- equations in The second law: the gap is now stated together with the ELBO gap
- The weight is work -> Work and heat
- Why one jump is not enough -> A small rare event
- The AIS setup -> From the bead to any path of distributions
- Forward and reverse path measures -> The path measure ratio
- Unbiasedness of AIS -> Jarzynski's equality
- The ELBO and its gap -> The second law

## Accepted exceptions
