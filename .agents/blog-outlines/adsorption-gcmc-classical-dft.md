---
post: 2026-05-21-adsorption-gcmc-classical-dft
status: approved 2026-12-31
---

# Outline: Filling a Pore: Gas Adsorption for ML Researchers

The author asked on 2026-12-31 to redraw the figure of the two routes, to move "What Should a Model Predict?" to the MADField post, and to use the derivations of GCMC and classical DFT from the GenU 2026 talk. That request is the approval recorded above. The order of the other sections is unchanged. The author approved the finished draft on the same day.

## Main point

GCMC and classical DFT solve the same problem, whose solution is one distribution over configurations: GCMC samples from it, and classical DFT rewrites it as an optimization over the density, where only the interaction between gas molecules has to be approximated.

## Reader

An ML researcher who knows Markov chain Monte Carlo and variational inference, but has not worked on adsorption.

## Opening

How much gas can we store in a given porous material at a given temperature and pressure? An animation fills MOF-5 with methane as the pressure rises.

## Ending

Both methods give a density, whose integral is the absolute uptake. The density is what a model such as MADField learns.

## Questions for the author

- Where should the story start? Proposed: as now, with methane filling MOF-5. Or: with the uptake as a regression problem.
  Answer: not raised by the author; the opening of the published post is kept.

## Sections

### Introduction

- Needed because: the reader wants to know how much gas a material holds.
- Gives the reader: uptake, isotherm, and the density as the quantity behind both.
- Used later by: How Does Pressure Affect Adsorption?
- Figure: methane filling MOF-5 as the pressure rises.

### How Does Pressure Affect Adsorption?

- Needed because: the uptake rose with the pressure outside, and we have not said how the outside sets the number inside.
- Gives the reader: the energy E(x) = U(x) - mu n of a configuration, and the grand canonical distribution (slides 15 and 16).
- Used later by: Grand Canonical Monte Carlo: Count the Molecules
- Figure: arrivals and departures in the tube.

### Adsorption in the Low-Pressure Limit

- Needed because: the distribution is simple when the gas molecules do not interact.
- Gives the reader: the density exp(mu - v), and why it fails in a crowded pore.
- Used later by: Picard iteration
- Figure: density without crowding against the exact one.

### Grand Canonical Monte Carlo: Count the Molecules

- Needed because: crowding has to be included, and we know the distribution up to a constant.
- Gives the reader: the acceptance rule derived from E(x), and averages over samples.
- Used later by: Two routes to one density
- Figure: moves in the tube and the histogram they build.

### Classical DFT: Solve for the Density

- Needed because: we want the density, and sampling every molecule only to average them seems wasteful.
- Gives the reader: the density as the solution of an optimization problem.
- Used later by: Comparison of GCMC and Classical DFT

#### From distributions to densities

- Needed because: we need a property that singles out the equilibrium density.
- Gives the reader: the minimization over distributions, done in two stages (slide 20).
- Used later by: Which part is hard?
- Figure: two distributions over the tube with the same density.

#### Which part is hard?

- Needed because: the first stage is as hard as the original problem.
- Gives the reader: four terms, of which three are known (slide 21).
- Used later by: Approximating the gas-gas term
- Figure: each term of E(x) above the term of the grand potential that it becomes.

#### Approximating the gas-gas term

- Needed because: one term has no formula.
- Gives the reader: the only approximation in classical DFT (slide 22).
- Used later by: Picard iteration

#### Picard iteration

- Needed because: we have an objective but no way to minimize it.
- Gives the reader: the fixed-point update with mixing (slide 23).
- Used later by: Two routes to one density
- Figure: the density in the tube settling step by step.

#### Two routes to one density

- Needed because: the tube is a toy, and the reader wants to see both methods on the crystal.
- Gives the reader: both methods end in the same kind of object.
- Used later by: Comparison of GCMC and Classical DFT
- Figure: MOF-5 at 65 bar, snapshots averaged and a density iterated.

### Comparison of GCMC and Classical DFT

- Needed because: the two totals in the figure differ.
- Gives the reader: Monte Carlo becomes slow, classical DFT is biased, and their densities still look alike.
- Used later by: What the Experiment Reports
- Figure: isotherms, insertion rates, and density maps.

### What the Experiment Reports

- Needed because: a prediction has to be compared with a measurement.
- Gives the reader: absolute uptake, excess uptake, working capacity.
- Used later by: ending
- Figure: absolute and excess isotherms.

### Summary

- Needed because: it closes the argument.
- Gives the reader: the two methods in two paragraphs.
- Used later by: ending

### The arrival curve

- Needed because: it says how the rates in the balance figure were computed (appendix, unchanged).
- Gives the reader: the arrival rate as an integral.
- Used later by: main point

### The tube

- Needed because: a reader may want to reproduce the tube (appendix, unchanged).
- Gives the reader: the wall energy and the functional of Percus.
- Used later by: main point

### Methane in MOF-5

- Needed because: a reader may want to reproduce the simulations (appendix, unchanged).
- Gives the reader: the structure, the force field, and the functional.
- Used later by: main point

### PC-SAFT in one paragraph

- Needed because: papers use this functional (appendix, unchanged).
- Gives the reader: what the name stands for and which parameters it has.
- Used later by: ending

## Terms

- gas-gas, framework, reservoir: How Does Pressure Affect Adsorption?

## Removed from the current post

- What Should a Model Predict?: the author asked to move it to the MADField post
- ads_twins: moved to the MADField post with the section
- adsorption_gcmc_cdft_particle_density: redrawn as ads_routes at the author's request
- A fixed-point iteration for the density -> Picard iteration
- What is the functional? -> Approximating the gas-gas term
- Deriving the acceptance rule: moved from the appendix into the GCMC section, because the author asked for the derivation
- equations in How Does Pressure Affect Adsorption?: rewritten in the notation of the talk
- equations in Adsorption in the Low-Pressure Limit: rewritten in the notation of the talk
- equations in Grand Canonical Monte Carlo: Count the Molecules: rewritten in the notation of the talk
- equations in Classical DFT: Solve for the Density: replaced by the derivation in the talk
- equations in What the Experiment Reports: only the symbol of the uptake changed
- equations in The arrival curve: only the symbols changed
- equations in The tube: only the name of the functional changed

## Accepted exceptions

- table: The tube: measured values in the appendix, unchanged from the published post
- table: Methane in MOF-5: measured values in the appendix, unchanged from the published post
