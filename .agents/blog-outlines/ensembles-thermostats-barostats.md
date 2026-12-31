---
post: 2026-03-14-ensembles-thermostats-barostats
status: approved 2026-12-31
---

# Outline: From Atoms to Temperature: Ensembles for ML Researchers

The author asked on 2026-12-31 for the new opening, for a clearer hierarchy of the sections on pressure, entropy and temperature, and for a figure for each. That request is the approval recorded above. The exact section titles are proposals and are open to change.

## Main point

An ensemble is the distribution over the atoms of a small system that follows from what its boundary lets through, and every macroscopic quantity is either an average over this distribution or a property of the distribution itself.

## Reader

An ML researcher who knows probability and calculus, but no thermodynamics.

## Opening

Suppose that we want to model the world as a collection of atoms. There are too many atoms, so we draw a boundary around a small system, keep track of every atom inside, and summarize the outside by a few numbers.

## Ending

Specifying an ensemble amounts to specifying a target distribution. What we can estimate depends on whether it needs samples, the normalization constant, or the dynamics.

## Questions for the author

- Where should the story start? Proposed: the problem of too many atoms (Introduction, Microscopic and Macroscopic Descriptions, From Atoms to Macroscopic Quantities). Or: the dataset at 300 K and 1 bar, as before.
  Answer: the problem of modeling the world of atoms.
- How should pressure, entropy and temperature be arranged? Proposed: one section with one subsection for each quantity, all at the same level.
  Answer: the author found the previous hierarchy weird and asked for elegant figures for each quantity; the arrangement here is the proposal.

## Sections

### Introduction

- Needed because: the reader wants to model atoms, and there are too many of them.
- Gives the reader: the separation into a small system and surroundings described by a few numbers.
- Used later by: The Boltzmann Distribution
- Figure: a protein in water whose surroundings fade into a temperature and a pressure; then the kicks of a gas on a wall.

### Microscopic and Macroscopic Descriptions

- Needed because: the introduction names two descriptions without defining them.
- Gives the reader: microstate, energy, macrostate.
- Used later by: From Atoms to Macroscopic Quantities
- Figure: none

### From Atoms to Macroscopic Quantities

- Needed because: we have two descriptions and no way to go from one to the other.
- Gives the reader: a definition of each macroscopic quantity in terms of atoms.
- Used later by: The Boltzmann Distribution

#### Pressure: the average push on a wall

- Needed because: the introduction showed that the push is steady, without computing it.
- Gives the reader: pressure as an average, and temperature as average kinetic energy in a gas.
- Used later by: Checking the definitions on the ideal gas
- Figure: one atom between two walls, at speed v and at speed 2v, with the average force m v^2 / l.

#### Entropy: the number of microstates

- Needed because: the gas argument does not define the temperature of a crystal, and heat flow is about how energy is shared.
- Gives the reader: entropy as a logarithm of a count, which a single snapshot does not have.
- Used later by: Temperature: how fast entropy grows with energy
- Figure: every arrangement of 1, 2 and 3 units of energy over three atoms.

#### Temperature: how fast entropy grows with energy

- Needed because: two objects in contact need a quantity that becomes equal.
- Gives the reader: beta as the slope of the log count.
- Used later by: From surroundings to an exponential
- Figure: the log counts of two boxes against the split of the energy, with equal slopes at the top of the sum.

#### Pressure and chemical potential: the other two slopes

- Needed because: the dataset also has a pressure, and boundaries can let volume and atoms through.
- Gives the reader: beta P and beta mu as slopes.
- Used later by: Statistical ensembles
- Figure: three pairs of boxes that exchange energy, volume, or atoms, with the quantity that becomes equal.

#### Checking the definitions on the ideal gas

- Needed because: pressure now has two definitions.
- Gives the reader: the same ideal gas law from counting.
- Used later by: Statistical ensembles
- Figure: none

### The Boltzmann Distribution

- Needed because: the system in the introduction is not isolated.
- Gives the reader: the distribution over the microstates of a system with surroundings.
- Used later by: Computing Macroscopic Quantities from the Partition Function

#### Sharing energy at random

- Needed because: the general argument is easier after a case that can be counted by hand.
- Gives the reader: a uniform distribution over arrangements gives a decaying distribution for one atom.
- Used later by: From surroundings to an exponential
- Figure: random swaps of energy; then the ten arrangements of three atoms, sorted by the energy of the first.

#### From surroundings to an exponential

- Needed because: real surroundings are too large to list.
- Gives the reader: the Boltzmann distribution.
- Used later by: Statistical ensembles
- Figure: energy taken by the system moves the surroundings down a straight line, and the exponential of this line is the Boltzmann factor.

#### Statistical ensembles

- Needed because: volume and atoms can cross the boundary as well.
- Gives the reader: NVE, NVT, NPT and muVT.
- Used later by: Sampling an Ensemble
- Figure: the four boxes.

### Computing Macroscopic Quantities from the Partition Function

- Needed because: the distribution is known and the macroscopic quantities have to be read off it.
- Gives the reader: free energy and heat capacity.
- Used later by: What a Generative Model Learns

#### Free energy: how much probability a set of microstates has

- Needed because: the average energy does not tell us which state of a protein we observe.
- Gives the reader: free energy combines the energy of the microstates with their number.
- Used later by: What a Generative Model Learns
- Figure: a narrow and a wide valley with the same average energy and different free energies.

#### Why do we call it free energy?

- Needed because: the name comes from work, and work has not appeared.
- Gives the reader: a change of F is work at fixed temperature.
- Used later by: What a Generative Model Learns
- Figure: work lifts the valley under fixed samples; heat moves samples in a fixed valley.

#### Heat capacity: the spread of the energy

- Needed because: averages alone do not use the fluctuations we have seen.
- Gives the reader: the heat capacity from the variance of the energy.
- Used later by: Thermostats
- Figure: the energy distribution against system size, and the heat capacity computed in two ways.

#### Summary of thermodynamic quantities

- Needed because: the definitions are spread over three sections.
- Gives the reader: each quantity in the laboratory and in terms of atoms.
- Used later by: What a Generative Model Learns

### Sampling an Ensemble

- Needed because: applications ask for averages over an ensemble, which we cannot integrate directly.
- Gives the reader: molecular dynamics as a way to sample microstates, and how it accounts for the surroundings.
- Used later by: What a Generative Model Learns

#### Thermostats

- Needed because: Newton's equations conserve energy.
- Gives the reader: Nosé-Hoover and Langevin dynamics.
- Used later by: What a Generative Model Learns
- Figure: one particle in a bowl under three rules.

#### Barostats

- Needed because: thermostats only let the energy vary, and the dataset in the introduction also has a pressure.
- Gives the reader: the volume as a piston driven by the difference between two pressures, and why the right average is not enough.
- Used later by: What a Generative Model Learns
- Figure: a box that expands until the two pressures agree; then the spread of the volume for two barostats against the exact law.

#### Grand canonical Monte Carlo

- Needed because: the number of atoms cannot change gradually, so molecular dynamics does not reach the last ensemble.
- Gives the reader: detailed balance, the rules for insertion and deletion, and the uptake of a porous material.
- Used later by: What a Generative Model Learns
- Figure: the three moves; the balance of insertions and deletions for an ideal gas; the filling of a porous material.

### What a Generative Model Learns

- Needed because: the introduction asked what a dataset at 300 K and 1 bar means.
- Gives the reader: the target distribution of the model and what its samples can and cannot tell.
- Used later by: ending

### Conclusion

- Needed because: the post ends.
- Gives the reader: an ensemble is a target distribution.
- Used later by: ending

## Terms

- temperature, pressure: Introduction
- microstate: Microscopic and Macroscopic Descriptions
- chemical potential: Pressure and chemical potential: the other two slopes
- free energy: Free energy: how much probability a set of microstates has
- work, heat: Why do we call it free energy?

## Removed from the current post

- Pressure as an average -> Pressure: the average push on a wall
- Entropy Counting Microstates -> Entropy: the number of microstates
- Temperature is a slope -> Temperature: how fast entropy grows with energy
- Revisiting the ideal gas -> Checking the definitions on the ideal gas
- First derivatives give macroscopic values -> Free energy: how much probability a set of microstates has
- Second derivatives give responses -> Heat capacity: the spread of the energy
- Barostats and Monte Carlo: the author asked on 2026-12-31 for more figures and explanations, so it is now two subsections, Barostats and Grand canonical Monte Carlo

## Accepted exceptions

