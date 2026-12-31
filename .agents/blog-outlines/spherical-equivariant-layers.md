---
post: 2026-02-02-spherical-equivariant-layers
status: approved 2026-12-31
---

# Outline: Spherical Equivariant Layers for 3D Atomic Systems

The author found the post loose on 2026-12-31, e.g., because it separated spherical tensors from spherical harmonics, and approved the plan below. The exact section titles are proposals and are open to change.

## Main point

If every feature is stacked from irreps of the rotation group, then spherical harmonics, one product, and a sum are enough to build a message passing layer that is equivariant for any choice of its weights.

## Reader

An ML researcher who knows neural networks and linear algebra, but no group theory.

## Opening

We are given the atoms of a molecule and want to predict its energy and forces. If we rotate the molecule, the energy should stay the same and the forces should rotate with it. Can we design a network that does this by construction?

## Ending

We know how every feature transforms whatever the weights are, which is why the force error of the equivariant model in the introduction stays constant as the molecule rotates.

## Questions for the author

- Where should the story start? Proposed: rotating a molecule (How Features Rotate, Spherical Harmonics, Clebsch-Gordan Tensor Products). Or: a working layer first, with the theory brought in as each part needs it.
  Answer: rotating a molecule, as now.
- Should the 2D figure of products as rectangles stay? Proposed: no, the split of the nine products is told once, in 3D.
  Answer: remove it.
- Which name should lead? Proposed: "type-l feature" throughout, with "spherical tensor" mentioned once as the term from physics.
  Answer: type-l feature.

## Sections

### Introduction

- Needed because: the reader wants predictions that rotate with the molecule.
- Gives the reader: the question of the post.
- Used later by: The Equivariant Layer
- Figure: none

#### High-Level Architecture

- Needed because: we need a network to modify.
- Gives the reader: message passing, equivariance, and the only argument for why the sum over neighbors can stay.
- Used later by: The Equivariant Layer
- Figure: one round of message passing; two force models on a rotating molecule.

### How Features Rotate

- Needed because: equivariance asks how a feature should transform, and we only know this for energies and forces.
- Gives the reader: the complete list of feature types.
- Used later by: Spherical Harmonics

#### Groups and Symmetries

- Needed because: rotating twice should agree with rotating once by the composition.
- Gives the reader: group and group action.
- Used later by: Group Representations
- Figure: a molecule rotated twice, and once.

#### Group Representations

- Needed because: features are vectors, so we need actions given by matrices.
- Gives the reader: representations, and equivariance for general features.
- Used later by: Irreducible Representations
- Figure: the matrix that rotates an energy and a force.

#### Circular Harmonics

- Needed because: energy and force were split by hand; we want the split for features computed from a direction.
- Gives the reader: one representation per frequency, in the plane.
- Used later by: Irreducible Representations, Spherical Harmonics
- Figure: the area under a rotating arrow; a rotated wave as a sum of two waves.

#### Irreducible Representations

- Needed because: we want blocks that cannot be split further.
- Gives the reader: irreps, direct sums, and the definition of a type-l feature.
- Used later by: Spherical Harmonics, The General Rule
- Figure: none

### Spherical Harmonics

- Needed because: we have defined type-l features but can only compute types 0 and 1.
- Gives the reader: a type-l feature for every l from the direction to a neighbor.
- Used later by: The Message
- Figure: all harmonics up to degree three.

#### Wigner-D Matrices

- Needed because: the claim that a row transforms together needs its matrix.
- Gives the reader: harmonics evaluated at a direction are type-l features.
- Used later by: Features as Functions on the Sphere
- Figure: none

#### Features as Functions on the Sphere

- Needed because: a sum of messages is not the harmonics of any single direction.
- Gives the reader: a type-l feature as coefficients of a shape, and its rotation as a rotation of the shape.
- Used later by: The Sum over Neighbors
- Figure: the five degree-two shapes; a tilted shape as a sum of the five.

#### Stacking Degrees and Channels

- Needed because: one type is rarely enough.
- Gives the reader: the feature of an atom.
- Used later by: The Message
- Figure: none

### Clebsch-Gordan Tensor Products

- Needed because: a message must combine the direction with the feature of the neighbor, and a linear layer cannot change the type.
- Gives the reader: the need for a product.
- Used later by: The Message

#### From Nine Products to Three Features

- Needed because: the dot product uses only three of the nine products.
- Gives the reader: the split of nine products into types 0, 1, and 2.
- Used later by: The General Rule
- Figure: the nine products; the three pieces and how each rotates.

#### The General Rule

- Needed because: the features of a layer have other degrees than one.
- Gives the reader: the allowed degrees and the CG tensor product.
- Used later by: The Message
- Figure: the matrix of a rotation before and after the change of basis; the matrix C with its rows written out, and one function in both bases.

### The Equivariant Layer

- Needed because: we can now fill in the message and update functions of the introduction.
- Gives the reader: the layer, one function at a time.
- Used later by: Modern Architectures
- Figure: none

#### The Message

- Needed because: this is the first function to fill in.
- Gives the reader: the message and the role of the filter degree.
- Used later by: The Sum over Neighbors
- Figure: which degrees each filter connects.

#### The Sum over Neighbors

- Needed because: summing loses information, and we want to know how much.
- Gives the reader: a higher maximum degree tells neighbors apart.
- Used later by: Making the Message Fast
- Figure: what an atom sees of three neighbors for three maximum degrees.

#### The Node Update

- Needed because: the message is linear in the features, and ReLU breaks equivariance.
- Gives the reader: the gate, and with it the complete layer.
- Used later by: The Output
- Figure: diagram of one layer, after all its parts are defined.

#### The Output

- Needed because: we want an energy and forces.
- Gives the reader: direct and gradient forces.
- Used later by: ending

#### Making the Message Fast

- Needed because: a high maximum degree is useful and expensive.
- Gives the reader: the edge-aligned frame of eSCN.
- Used later by: Modern Architectures
- Figure: harmonics of an edge as it is rotated onto the z axis.

### Modern Architectures

- Needed because: the reader will meet variants of this layer.
- Gives the reader: which part each model changes.
- Used later by: ending
- Figure: none

## Terms

- message, update: High-Level Architecture
- harmonic: Spherical Harmonics
- degree, order: Spherical Harmonics
- filter: The Message
- gate: The Node Update

## Removed from the current post

- Mathematical Foundations -> How Features Rotate
- Spherical Harmonics and Spherical Tensors -> Spherical Harmonics
- Spherical Tensors: the definition moves to Irreducible Representations, the stacking to Stacking Degrees and Channels, and the argument for the sum stays in the introduction only
- The Idea -> Clebsch-Gordan Tensor Products
- The Naive Tensor Product -> From Nine Products to Three Features
- The Change-of-Basis Solution -> The General Rule
- Computational Considerations -> Making the Message Fast
- General Architectural Framework -> The Equivariant Layer
- Building Blocks -> The Message
- Nonlinearities and Output -> The Node Update
- eq_area: the split of the nine products is told once, in 3D

## Accepted exceptions
