---
post: 2026-05-21-molecular-dynamics-enhanced-sampling
status: approved 2026-12-31
---

# Outline: Escaping Energy Valleys: Enhanced Sampling for ML Researchers

The author gave the new order on 2026-12-31: a two-dimensional part that needs no collective variable (steered molecular dynamics, then umbrella sampling, then metadynamics), then collective variables for high-dimensional problems, with umbrella sampling redefined and alanine dipeptide as the high-dimensional example. That request is the approval recorded above. Later the same day they asked for umbrella sampling to be explained as non-adaptive metadynamics, not as waiting for equilibrium: place springs to go over the transition states, then the adaptive version. They also asked for the collective variable section to start with the high-dimensional example and only then turn to the two angles. The exact section titles are proposals.

## Main point

Enhanced sampling is importance sampling with a bias potential that we can put directly on the coordinates in two dimensions, but in a molecule it has to act on a collective variable, and the choice of this variable matters more than the choice of the algorithm.

## Reader

An ML researcher who knows importance sampling, but no molecular simulation.

## Opening

We simulate the motion of atoms and average over the trajectory. A bead in a landscape with two valleys shows that nearly all of the simulated time is spent waiting for a jump from one valley to the other.

## Ending

The bias, its construction, and the coordinate can all be learned, but we still need samples from all relevant states.

## Questions for the author

- Where should the story start? Proposed: the two-dimensional bead without collective variables. Or: the molecule, as before.
  Answer: a two-dimensional example where we do not need collective variables, with a proper enhanced sampling algorithm defined on it.
- In which order should the methods appear? Proposed: steered molecular dynamics, umbrella sampling, metadynamics.
  Answer: steered molecular dynamics before umbrella sampling, which is motivated as the way to obtain minimal bias; metadynamics also before collective variables.
- Which is the high-dimensional example? Proposed: alanine dipeptide.
  Answer: alanine dipeptide, after collective variables.

## Sections

### Introduction

- Needed because: this is the opening
- Gives the reader: the waiting time, and the plan of two dimensions first and a molecule second
- Used later by: Estimating Free Energy Differences Using Molecular Dynamics
- Figure: the bead that waits and jumps (md_stuck)

### Estimating Free Energy Differences Using Molecular Dynamics

- Needed because: the introduction asks for the relative stability of A and B
- Gives the reader: the free energy difference, Langevin dynamics, and why the wait is exponential
- Used later by: Importance Sampling with a Bias Potential

### Importance Sampling with a Bias Potential

- Needed because: only the equilibrium probabilities matter, so we may change the dynamics
- Gives the reader: the bias and the reweighting formula
- Used later by: Steered Molecular Dynamics: Dragging the Bead
- Figure: removing the ridge and reweighting (md_reweight)

### Steered Molecular Dynamics: Dragging the Bead

- Needed because: the fixed bias used our knowledge of the ridge, and now we only know where A and B are
- Gives the reader: the quadratic bias, the work, Jarzynski's equality, and why fast pulls give weights with a high variance and a systematic error
- Used later by: Umbrella Sampling: Placing Springs over the Ridge
- Figure: fast and slow pulls with the work of each (md_steer); the estimate against the duration of a pull (md_pull_error)

### Umbrella Sampling: Placing Springs over the Ridge

- Needed because: the moving spring helped by carrying the bead over the transition states, and fixed springs can do this without work
- Gives the reader: springs placed from A to B and over the ridge, pieces of the density, and how overlaps fix their scales
- Used later by: Metadynamics: Placing the Bias Adaptively
- Figure: a grid of springs and the pieces of the density (md_grid)

### Metadynamics: Placing the Bias Adaptively

- Needed because: the springs have to be placed before the first sample
- Gives the reader: the adaptive counterpart of umbrella sampling, and its well-tempered version
- Used later by: Collective Variables
- Figure: round hills in the plane (md_round)

### Collective Variables

- Needed because: the springs and hills cover the plane, and we want to know what happens for the 66 coordinates of a molecule
- Gives the reader: the failure of springs on all coordinates (grid, then straight line), then the two angles that describe the transition, then the collective variable, its free energy profile, and the biased density
- Used later by: Enhanced Sampling Along a Collective Variable
- Figure: the straight line from A to B (md_straight), without the angles; then turning two bonds as a dot in a plane (md_angles)

### Enhanced Sampling Along a Collective Variable

- Needed because: the three methods were defined with a bias on all coordinates
- Gives the reader: the same methods with s in place of x, which now return an unknown profile
- Used later by: How Should We Choose a Collective Variable?

#### Umbrella sampling and steered molecular dynamics

- Needed because: the spring has to act on s
- Gives the reader: windows along s, pieces of F(s), and the profile from pulls
- Used later by: Example of alanine dipeptide
- Figure: windows along x (md_umbrella); the profile from pulls (md_pull_profile)

#### Metadynamics

- Needed because: the hills have to be functions of s
- Gives the reader: the bias as an estimate of the profile
- Used later by: Example of alanine dipeptide
- Figure: hills along x (md_fill)

#### Example of alanine dipeptide

- Needed because: this is the high-dimensional problem that motivated the variable
- Gives the reader: the method on a real molecule, against plain runs that are wrong in opposite directions
- Used later by: How Should We Choose a Collective Variable?
- Figure: plain and metadynamics runs (md_alanine)

### How Should We Choose a Collective Variable?

- Needed because: x and the two angles were given to us
- Gives the reader: how a bad variable fails without warning
- Used later by: Comparison of the Free Energy Estimates
- Figure: metadynamics along y (md_wrong)

#### The ideal coordinate

- Needed because: we want to know what y lacks
- Gives the reader: the committor, and slowness as a target
- Used later by: Learn the coordinate
- Figure: the committor (md_committor)

### Comparison of the Free Energy Estimates

- Needed because: every method has answered the same question and we have not compared the answers
- Gives the reader: the coordinate matters more than the algorithm
- Used later by: Applications of Machine Learning
- Figure: 100 repeats of each method (md_score)

### Applications of Machine Learning

- Needed because: we chose the variable and the bias by hand
- Gives the reader: which parts can be learned
- Used later by: ending

#### Learn the coordinate

- Needed because: the coordinate matters the most
- Gives the reader: time-lagged objectives and BioEmu-CV
- Used later by: ending

#### Learning a bias force

- Needed because: learning a coordinate needs data with transitions
- Gives the reader: transition paths and TPS-DPS
- Used later by: ending

#### Generate the samples directly

- Needed because: every method so far runs a simulation
- Gives the reader: Boltzmann generators, and the shared need for coverage
- Used later by: ending

### Summary

- Needed because: the post ends
- Gives the reader: what each method corrects for
- Used later by: ending

## Terms

- work: Steered Molecular Dynamics: Dragging the Bead
- hills: Metadynamics: Placing the Bias Adaptively
- profile: Collective Variables

## Removed from the current post

- Umbrella Sampling, Many Small Problems -> Umbrella Sampling: Placing Springs over the Ridge
- Metadynamics, Fill the Valleys -> Metadynamics: Placing the Bias Adaptively
- Pulling, What the Work Tells Us -> Steered Molecular Dynamics: Dragging the Bead
- md_pulls: split into md_steer and md_pull_error in two dimensions, and md_pull_profile along x
- Appendix: the author did not see why it exists. The landscape and the correction of the metadynamics weights moved to the main text; the settings are in the scripts, and the other formulas are in the cited papers
- Umbrella Sampling, Stopping the Spring -> Umbrella Sampling: Placing Springs over the Ridge
- Metadynamics, Filling the Valleys -> Metadynamics: Placing the Bias Adaptively
- md_routes: split into md_straight and md_angles, so that the molecule comes before the angles

## Accepted exceptions
