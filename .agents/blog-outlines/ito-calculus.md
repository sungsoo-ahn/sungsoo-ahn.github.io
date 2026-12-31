---
post: 2026-12-29-ito-calculus
status: approved 2026-12-31
---

# Outline: Itô Calculus: The Chain Rule for Noisy Paths

On 2026-12-31 the author asked why Example 2 does not start directly from the left and right Riemann sums, and approved merging it with "Two answers for one integral". That request is the approval recorded above. It covers Example 2 and the start of Itô's Lemma; all other sections describe the post as it already was.

## Main point

Squared random kicks add up to elapsed time, so noise needs its own integral and a chain rule with one extra term.

## Reader

An ML researcher who knows calculus and basic probability, but no stochastic calculus.

## Opening

Many things move by following a rule while being pushed at random: a diffusion model, a molecule, Einstein's particle in water.

## Ending

The Fokker-Planck equation, i.e., the density of all particles, which is where Einstein started.

## Questions for the author

- Where should Example 2 start? Proposed: directly from the left and right sums of the integral of w dw. Or: from the growth of x^2 and the ordinary chain rule, as before.
  Answer: directly from the two sums; the question about x^2 moves to Itô's Lemma.

## Sections

### Introduction

- Needed because: the reader meets SDEs in diffusion models and molecular dynamics.
- Gives the reader: an SDE as an integral equation, because the noise has no velocity.
- Used later by: Why We Need a New Calculus
- Figure: drift, noise, and both.

#### Two ways to define an ODE

- Needed because: an SDE is an ODE with a random term, so we first need the meaning of an ODE.
- Gives the reader: a definition by a derivative and one by an integral.
- Used later by: An SDE keeps only one of them
- Figure: none

#### An SDE keeps only one of them

- Needed because: the noise is added to both definitions.
- Gives the reader: the noise has no velocity, so only the integral is left.
- Used later by: Why We Need a New Calculus
- Figure: drift, noise, and both.

### Why We Need a New Calculus

- Needed because: the noise integral has no definition yet.
- Gives the reader: the ordinary definition fails for noise.
- Used later by: The Itô Integral
- Figure: none

#### What an ordinary integral is

- Needed because: we want to reuse its definition.
- Gives the reader: the start sum and the end sum agree, because their difference is 1/n.
- Used later by: Example 2: the noise integral $$\int_0^T w\,dw$$
- Figure: slabs that shrink.

#### Does the definition work for noise?

- Needed because: the ordinary definition is the natural first try.
- Gives the reader: the same limit of sums with kicks instead of time.
- Used later by: Example 2: the noise integral $$\int_0^T w\,dw$$
- Figure: none

#### Example 1: the noise integral $$\int_0^T dw$$

- Needed because: a constant integrand is the simplest test.
- Gives the reader: the definition works when the choice of the point cannot matter.
- Used later by: Itô's Lemma
- Figure: none

#### Example 2: the noise integral $$\int_0^T w\,dw$$

- Needed because: the next simplest integrand is the path itself, and now the choice can matter.
- Gives the reader: the two sums differ by the squared kicks, which do not vanish; the ordinary answer is their average.
- Used later by: The Itô Integral
- Figure: one square per step, stacks of squares, running totals of both sums.

### The Itô Integral

- Needed because: there are several limits, so we have to choose one.
- Gives the reader: the Itô integral and its mean of zero.
- Used later by: Itô's Lemma
- Figure: none

#### Squared kicks add up to time

- Needed because: the start sum contains the squared kicks.
- Gives the reader: their sum is T along a single path.
- Used later by: Itô's Lemma
- Figure: stacks for one Brownian path.

#### The other two choices

- Needed because: the end and the average also have limits.
- Gives the reader: the backward Itô and Stratonovich integrals.
- Used later by: main point
- Figure: none

### Itô's Lemma

- Needed because: the ordinary chain rule says that x^2 does not grow on average, but its average is T.
- Gives the reader: the chain rule with the second-order term.
- Used later by: Using the Lemma
- Figure: none

#### First, a quadratic function

- Needed because: x^2 is a quadratic function, and the coefficients show where the correction comes from.
- Gives the reader: the correction comes from the curvature.
- Used later by: Any smooth function
- Figure: the two parts of the change.

#### Any smooth function

- Needed because: most functions are not quadratic.
- Gives the reader: the same argument with a Taylor expansion.
- Used later by: Adding the drift
- Figure: one kick to each side, and the average height.

#### Adding the drift

- Needed because: SDEs in practice have a drift.
- Gives the reader: Itô's lemma in one dimension.
- Used later by: Using the Lemma
- Figure: none

#### The correction along one path

- Needed because: the lemma is stated, but not yet seen on a path.
- Gives the reader: the correction measured along one path.
- Used later by: main point
- Figure: the gap along one path.

### More Than One Dimension

- Needed because: images and molecules have many coordinates.
- Gives the reader: the lemma with the Laplacian.
- Used later by: Using the Lemma
- Figure: bowl, saddle and hill.

### Using the Lemma

- Needed because: the reader wants to see the lemma at work.
- Gives the reader: two facts about diffusion models.
- Used later by: main point
- Figure: none

#### Why the variance is preserved

- Needed because: the name of the variance-preserving SDE asks for a reason.
- Gives the reader: the variance stays at one.
- Used later by: main point
- Figure: none

#### Why fine detail disappears first

- Needed because: images lose detail before shape.
- Gives the reader: the decay rate of each frequency.
- Used later by: main point
- Figure: detail that fades.

### From One Function to the Whole Density

- Needed because: Einstein asked about the density, not about one function.
- Gives the reader: the way from the lemma to the density.
- Used later by: ending
- Figure: none

#### The generator

- Needed because: we need the average change of any function.
- Gives the reader: the generator.
- Used later by: Moving the generator onto the density
- Figure: none

#### Moving the generator onto the density

- Needed because: the density should not depend on a test function.
- Gives the reader: the adjoint.
- Used later by: The Fokker-Planck equation
- Figure: one table summed in two ways.

#### The Fokker-Planck equation

- Needed because: both sides now hold for every function.
- Gives the reader: the equation for the density.
- Used later by: ending
- Figure: none

### Appendix: What If the Kicks Scaled Differently?

- Needed because: the whole post used that a kick has variance dt.
- Gives the reader: why no other choice works.
- Used later by: main point
- Figure: none

#### Independent kicks allow only one scaling

- Needed because: a missing square root is an easy mistake.
- Gives the reader: only the variance dt is independent of the step size.
- Used later by: main point
- Figure: paths for three scalings.

#### Other scalings need kicks with a memory

- Needed because: the argument assumed independent kicks.
- Gives the reader: fractional Brownian motion and its limits.
- Used later by: main point
- Figure: paths and stacks for three scalings.

## Terms

- start sum, end sum: What an ordinary integral is

## Removed from the current post

- Two answers for one integral: merged into Example 2 at the author's request, so that the two sums are compared once.
- Example 1: the noise integral of $$dx = dw$$ -> Example 1: the noise integral $$\int_0^T dw$$
- Example 2: the noise integral of $$dy = x\,dw$$ -> Example 2: the noise integral $$\int_0^T w\,dw$$

## Accepted exceptions
