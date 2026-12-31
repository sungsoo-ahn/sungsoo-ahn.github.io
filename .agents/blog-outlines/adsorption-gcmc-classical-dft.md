---
post: 2026-05-21-adsorption-gcmc-classical-dft
status: approved 2026-12-31
---

# Outline: Filling a Pore: Gas Adsorption for ML Researchers

The author asked on 2026-12-31 to rewrite and tighten the post, because it was hard to read and the text did not match the equations ("what is first part?"). They asked for more figures, especially for the derivation of classical DFT, for GCMC in two dimensions, and for actual MOF structures from CIFs. That request is the approval recorded above. The section titles inside the classical DFT section are proposals that the author has not confirmed.

## Main point

GCMC and classical DFT solve the same problem, whose solution is one distribution over configurations: GCMC samples from it, and classical DFT rewrites it as an optimization over the density, where only the interaction between gas molecules has to be approximated.

## Reader

An ML researcher who knows Markov chain Monte Carlo and variational inference, but has not worked on adsorption.

## Opening

How much gas can we store in a given porous material at a given temperature and pressure? An animation fills MOF-5 with methane as the pressure rises.

## Ending

Both methods give a density, whose integral is the uptake. The density is what a model such as MADField learns.

## Questions for the author

- Where should the story start? Proposed: as now, with methane filling MOF-5. Or: with the uptake as a regression problem.
  Answer: not raised by the author; the opening of the published post is kept.

## Sections

### Introduction

- Needed because: the reader wants to know how much gas a material holds.
- Gives the reader: uptake, isotherm, CIF, and the density as the quantity behind the uptake.
- Used later by: How Does Pressure Affect Adsorption?
- Figure: methane filling MOF-5 as the pressure rises; four MOFs drawn from their CIFs.

### How Does Pressure Affect Adsorption?

- Needed because: the uptake rose with the pressure outside, and we have not said how the outside sets the number inside.
- Gives the reader: a plane through MOF-5 as the running example, the energy E(x) = U(x) - mu n, and the grand canonical distribution.
- Used later by: Grand Canonical Monte Carlo: Count the Molecules
- Figure: the plane in the crystal and the energy in it; configurations and the distribution of n at three pressures.

### Adsorption in the Low-Pressure Limit

- Needed because: the distribution is simple when the gas molecules do not interact.
- Gives the reader: the density exp(mu - v), and why it fails in a crowded pore.
- Used later by: Picard iteration
- Figure: density without interaction against Monte Carlo at 1 and 65 bar.

### Grand Canonical Monte Carlo: Count the Molecules

- Needed because: crowding has to be included, and we know the distribution up to a constant.
- Gives the reader: the acceptance rule as target ratio times proposal ratio, and averages over samples.
- Used later by: Comparison of GCMC and Classical DFT
- Figure: single proposals in the plane with their acceptance numbers, and the density that they build up.

### Classical DFT: Solve for the Density

- Needed because: we want the density, and sampling every molecule only to average them seems wasteful.
- Gives the reader: the density as the solution of an optimization problem.
- Used later by: Comparison of GCMC and Classical DFT

#### Minimize over distributions

- Needed because: we need a property that singles out the equilibrium density.
- Gives the reader: the grand canonical distribution minimizes average energy minus entropy.
- Used later by: Minimize over densities

#### Minimize over densities

- Needed because: a distribution over all configurations is what we wanted to avoid.
- Gives the reader: the inner minimization at a fixed density, the grand potential, and the outer minimization.
- Used later by: Split the objective into four terms
- Figure: both minimizations for two spots, where the inner one is a search over one number.

#### Split the objective into four terms

- Needed because: the inner minimization is as hard as the original problem.
- Gives the reader: framework, reservoir and entropy without a search, and the definition of the gas-gas term.
- Used later by: Approximate the gas-gas term
- Figure: two distributions with one density; each term of the grand potential as a map over the plane.

#### Approximate the gas-gas term

- Needed because: one term has no formula.
- Gives the reader: the only approximation in classical DFT, written out, and the direction of its error.
- Used later by: Picard iteration

#### Picard iteration

- Needed because: we have an objective but no way to minimize it.
- Gives the reader: the fixed-point update with mixing.
- Used later by: Comparison of GCMC and Classical DFT
- Figure: one update as a product of two maps, repeated until the density stops changing.

### Comparison of GCMC and Classical DFT

- Needed because: the plane is a toy, and the reader wants to see both methods on the crystal.
- Gives the reader: classical DFT is biased, Monte Carlo becomes slow, and their densities still look alike.
- Used later by: What the Experiment Reports
- Figure: two routes to one density at 65 bar; isotherms and insertion rates; density maps.

### What the Experiment Reports

- Needed because: a prediction has to be compared with a measurement.
- Gives the reader: absolute uptake, excess uptake, working capacity.
- Used later by: ending
- Figure: absolute and excess isotherms.

### Summary

- Needed because: it closes the argument.
- Gives the reader: the two methods in two paragraphs.
- Used later by: ending

## Terms

- gas-gas, framework, reservoir: How Does Pressure Affect Adsorption?
- entropy: Minimize over distributions

## Removed from the current post

- From distributions to densities: split into "Minimize over distributions" and "Minimize over densities", one for each step
- Which part is hard? -> Split the objective into four terms
- Approximating the gas–gas term -> Approximate the gas–gas term
- Two routes to one density: merged into the comparison, which now opens with the full crystal
- The arrival curve: belonged to the removed balance figure
- The tube: the one-dimensional example is replaced by the plane through MOF-5, because the author asked for two dimensions and actual structures
- Methane in MOF-5: production notes, which the author does not want in posts; they are in the scripts
- PC-SAFT in one paragraph: one sentence in the comparison is enough
- ads_balance: the tube is gone, and the distribution of n in the plane shows the effect of the pressure
- ads_relax: replaced by ads_picard in the plane
- equations in How Does Pressure Affect Adsorption?: the three names of the same knob are reduced to mu, with the fugacity in a footnote
- equations in Classical DFT: Solve for the Density: the entropy is split with one identity, which also defines the gas-gas term
- Appendix: see its four parts above
- equations in Adsorption in the Low-Pressure Limit: the density is now one line in which Q cancels
- equations in Grand Canonical Monte Carlo: Count the Molecules: the two ratios of the acceptance rule are labelled
- equations in Picard iteration: the four derivatives are labelled like the four terms
- equations in What the Experiment Reports: only the colors changed
- reference percus1976: cited only for the tube
- reference peng1976: cited only for the production notes
- reference dubbeldam2016: cited only for the production notes
- reference ran2024: cited only for the production notes
- reference roth2002: cited only for the production notes

## Accepted exceptions
