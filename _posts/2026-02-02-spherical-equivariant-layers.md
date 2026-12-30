---
layout: post
title: "Spherical Equivariant Layers for 3D Atomic Systems"
date: 2026-02-02
last_updated: 2026-12-30
description: "Understanding the spherical equivariant layers that power modern molecular neural networks, from group theory foundations to Clebsch-Gordan tensor products."
post_type: tutorial
selected: true
authors: ["Sungsoo Ahn"]
order: 2
series: ml-for-science
series_title: "ML for Science Foundations"
series_description: "A guided route through scientific ML topics: quantum chemistry, equivariant molecular models, electrocatalysis, and protein design."
series_order: 2
categories: [geometric-deep-learning]
tags: [geometric-deep-learning, equivariance, spherical-harmonics]
toc:
  sidebar: left
related_posts: false
---

<p style="color: #666; font-size: 0.9em; margin-bottom: 1.5em;">
<em>Note: This post is based on material I previously studied with <a href="https://seongsukim-ml.github.io/">Seongsu Kim</a>. For readers who want to go deeper, I highly recommend <a href="https://arxiv.org/abs/2512.13927">Sophia Tang's tutorial</a>, <a href="https://uvagedl.github.io/">Erik Bekkers' lecture series</a>, and <a href="https://arxiv.org/abs/2312.07511">Duval et al.'s Hitchhiker's Guide</a>. All three provide comprehensive treatments with beautiful figures.</em>
</p>

## Introduction

Neural networks for 3D atomic systems, from Tensor Field Networks to modern architectures such as MACE and eSCN, build rotational equivariance into the model so that learned interactions generalize across orientations. When a molecule rotates in space, their internal representations rotate with it, so vector predictions such as forces transform correctly. Equivariance does not make the model accurate by itself; it removes a symmetry the model would otherwise have to relearn from data.

### High-Level Architecture

Each atom $$i$$ is associated with a position $$\mathbf{r}_i$$ and a node feature $$\mathbf{h}_i$$. Its neighboring atoms are denoted by $$\mathcal{N}(i)$$, and the edge from atom $$j$$ to atom $$i$$ is described by the relative displacement

$$\mathbf{r}_{ij} = \mathbf{r}_j - \mathbf{r}_i.$$

A standard GNN layer consists of two steps: first computing messages on edges, and then aggregating these messages at each node to update its feature:

$$
\begin{aligned}
\mathbf{m}_{ij} &= \phi(\mathbf{h}_j, \mathbf{r}_{ij}), \\
\mathbf{m}_i &= \sum_{j \in \mathcal{N}(i)} \mathbf{m}_{ij}, \\
\mathbf{h}'_i &= \psi(\mathbf{h}_i, \mathbf{m}_i).
\end{aligned}
$$

Here, $$\mathbf{m}_{ij}$$ is the message sent from atom $$j$$ to atom $$i$$, $$\mathbf{m}_i$$ is the aggregated message at atom $$i$$, and $$\phi$$ and $$\psi$$ are learned functions. The summation over $$j$$ is the graph aggregation step. It is permutation-invariant with respect to the ordering of neighbors, but it does not by itself guarantee rotational equivariance.

Spherical equivariant networks preserve this message-passing structure, but modify the edge function. Instead of using an unconstrained function $$\phi$$, they replace it with an equivariant function $$\phi_{\mathrm{eq}}$$. This function is designed so that, when the molecule is rotated, its input features and output messages transform consistently under the same rotation. The node update $$\psi$$ and output readout must obey compatible transformation rules as well; an equivariant edge function alone does not make the whole network equivariant. In practical spherical equivariant networks, $$\phi_{\mathrm{eq}}$$ is constructed using spherical harmonics, radial functions, and Clebsch-Gordan tensor products, and $$\psi$$ uses equivariant nonlinearities.

{% include figure.liquid loading="eager" path="assets/img/blog/eq_layer.svg" alt="Diagram of one layer. Brackets mark three equations. The neighbor feature, the direction encoded by spherical harmonics, and a function of the distance enter a product that forms the message. Messages are summed over neighbors. The sum enters an update with a linear map and a gate." class="img-fluid rounded" zoomable=true caption="One spherical equivariant layer, with the three equations above the boxes that compute them. In the message, the neighbor's feature \(\mathbf{h}_j\) meets the geometry of the edge \(\mathbf{r}_{ij}\) in a product \(\otimes_{\mathrm{cg}}\). The direction of the edge enters through spherical harmonics \(Y^{(\ell_f)}\), and its length through a learned function \(W\). The rest of the post explains each box." %}

The central question is how to make $$\phi_{\mathrm{eq}}$$ expressive while preserving the required rotation law. A standard MLP cannot be applied directly to geometric features. For example, if a feature represents a direction, such as a 3D vector, a generic MLP can destroy its geometric meaning: after the MLP is applied, the resulting feature may no longer rotate consistently with the molecule. Equivariant models therefore need operations whose algebra preserves the transformation rules of geometric features.

> **Equivariance.** A function $$\phi$$ is equivariant with respect to a symmetry, such as rotation, if transforming the input and then applying $$\phi$$ gives the same result as applying $$\phi$$ first and then transforming the output. For example, if we rotate a molecule $$\mathbf{x}$$ by a rotation $$R$$ and then predict forces, we should obtain the same result as predicting forces first and then rotating them:
>
> $$\phi(R\,\mathbf{x}) = R\,\phi(\mathbf{x}) \quad \text{for every rotation } R$$
>
> If the output is a single number such as an energy, rotating it does nothing, and we call $$\phi$$ invariant: $$\phi(R\,\mathbf{x}) = \phi(\mathbf{x})$$. Groups and representations make these statements precise.
{: .block-definition }

To see what this definition means in practice, consider two small models that learn the forces in a toy molecule held together by springs. Both models see the molecule only in its upright position $$\mathbf{x}$$. We then rotate it by a growing angle and ask both models for the forces $$\phi(R\,\mathbf{x})$$ on the rotated molecule:

{% include animation.liquid path="assets/img/blog/eq_forces.webp" still="assets/img/blog/eq_forces-still.webp" alt="Top: a small upright molecule labeled x with its forces, and an arrow labeled turn by R. Middle: the turned molecule R x in two panels. On the left, the teal arrows turn with the molecule. On the right, the red arrows grow and point in wrong directions. Bottom: the force error stays near zero for the left model and rises to about 360 percent for the right one." caption="Top: the upright molecule \(\mathbf{x}\) with its forces. Middle: the turned molecule \(R\,\mathbf{x}\) with the forces \(\phi(R\,\mathbf{x})\) from each model. The equivariant layer is the kind built in this post, and its arrows are the upright ones turned by \(R\). The plain network has two hidden layers. Its arrows should match the gray ones, which are the true forces. It reads a turned molecule as a badly distorted one, and after a large turn it pulls the atoms back toward where they used to be. Bottom: the size of the mismatch for each angle." %}

The equivariant model never saw a rotated molecule either. It still predicts the right forces, because the two sides of the equation agree for any choice of its weights.

The other figures in this post are organized in the same way. The equation is written at the top, and each object is labeled with its symbol. When an object turns, we have applied $$R$$ to it, and the question is how the numbers that describe it change. There are two exceptions, which we point out when they appear.

## Mathematical Foundations

### Groups and Symmetries

For 3D atomic systems, the key symmetry is rotation: rotating a molecule shouldn't change its predicted energy, and predicted forces should rotate along with the molecule. A precise account needs the full collection of 3D rotations and their composition rules.

A group is the natural mathematical structure for a set of transformations. For 3D rotations, any two rotations compose to another rotation, every rotation has an inverse, and one rotation does nothing. Together with associativity of composition, closure, inverses, and an identity element give the group axioms. The special orthogonal group $$SO(3)$$ is the group of all 3D rotations, represented concretely as $$3 \times 3$$ orthogonal matrices with determinant $$+1$$. This is the primary symmetry group for equivariant neural networks on 3D atomic systems. Reflections and translations can also be included, but they are outside the scope of this post.[^translation]

A group action describes how a group transforms the elements of some space $$X$$. For each group element $$g \in G$$ and each point $$x \in X$$, the action produces a transformed point $$g \cdot x \in X$$.

The action must satisfy two properties: the identity element does nothing ($$e \cdot x = x$$), and composing group elements before acting is the same as acting sequentially ($$(g_1 \cdot g_2) \cdot x = g_1 \cdot (g_2 \cdot x)$$). For example, $$SO(3)$$ acts on 3D space by rotating vectors: $$R \cdot \mathbf{v} = R\mathbf{v}$$. Representations, defined next, are group actions whose transformations are linear maps on a vector space.

### Group Representations

Once the symmetry is fixed, the next question is how different features transform under it. A scalar such as energy does not change when the molecule rotates. A vector such as force rotates with the molecule. Higher-order quantities such as quadrupole moments transform in more complex ways. *Group representations* formalize these transformation laws, letting us categorize features by their response to rotation.

> **Group representation.** A representation of a group $$G$$ assigns to each group element $$g$$ an invertible matrix $$D(g)$$ acting on a vector space $$V$$, such that the matrices respect the group structure: $$D(g_1 \cdot g_2) = D(g_1) D(g_2)$$.
>
> The vector space $$V$$ is called the carrier space.[^carrier] A representation has two components:
> - The carrier space $$V$$: the vector space whose elements get transformed
> - The representation matrices $$D(g)$$: the linear transformations that act on $$V$$
{: .block-definition }

For example, consider 3D vectors like position or velocity. The carrier space is $$\mathbb{R}^3$$, and for each rotation $$R \in SO(3)$$, the representation matrix is the $$3 \times 3$$ rotation matrix itself. When we rotate a vector $$\mathbf{v}$$, we compute $$R\mathbf{v}$$: the rotation matrix acts on elements of the carrier space.

For feature vectors to transform predictably, each feature type needs an associated representation. The simplest is the trivial representation, where every group element maps to the identity matrix; the carrier space is $$\mathbb{R}^1$$ (scalars), and rotations leave scalars unchanged. The standard representation of $$SO(3)$$ uses the $$3 \times 3$$ rotation matrices on the carrier space $$\mathbb{R}^3$$, describing how ordinary 3D vectors transform.

### Irreducible Representations

The trivial and standard representations are only two examples from an infinite family. In fact, we can always make new representations out of old ones. For example, suppose that we stack an energy $$E$$ and a force $$\mathbf{v}$$ into a single feature with four components. When the molecule rotates, this feature transforms as

$$\begin{bmatrix} E \\ \mathbf{v} \end{bmatrix} \;\mapsto\; \begin{bmatrix} 1 & 0 \\ 0 & R \end{bmatrix} \begin{bmatrix} E \\ \mathbf{v} \end{bmatrix}$$

The $$4 \times 4$$ matrix satisfies the definition above, so it is a valid representation. But it tells us nothing new: it is the trivial representation and the standard representation placed side by side.

This is not always easy to notice. Suppose that we store the same feature as $$(E + v_1,\; E - v_1,\; v_2,\; v_3)$$. No information is lost, but for a general rotation all $$16$$ entries of the new $$4 \times 4$$ matrix are nonzero. It looks like a new way to rotate, even though it is still one scalar and one vector, written in a different basis.

So we should not try to design a separate layer for every possible representation. The natural next question is whether a representation can be broken into simpler pieces, and which pieces cannot be broken any further. If we know these pieces and how each of them rotates, then we know how every feature rotates.

> **Irreducible representation.** A representation $$D$$ is reducible if there exists a change-of-basis matrix $$P$$ such that:
>
> $$P\,D(g)\,P^{-1} = \begin{bmatrix} D_1(g) & 0 \\ 0 & D_2(g) \end{bmatrix} \quad \text{for all } g \in G$$
>
> In the new basis, the representation is a direct sum $$D_1 \oplus D_2$$, meaning the carrier space splits into independent subspaces that don't mix under the group action. A representation that *cannot* be decomposed this way is called irreducible.[^irreps]
{: .block-definition }

Note that a single $$P$$ has to work for all group elements at once. For the mixed feature above, $$P$$ is the matrix that recovers $$(E, \mathbf{v})$$ from the four mixed numbers, and the two blocks are $$D_1 = 1$$ and $$D_2 = R$$. The splitting stops here. The scalar has only one component, and the vector cannot be split because rotations can take any direction to any other, so no axis or plane stays separate from the rest.

Irreducible representations (irreps) are the basic building blocks: every finite-dimensional continuous representation of $$SO(3)$$ can be decomposed into a direct sum of irreps by an appropriate change of basis. This is why the features in the rest of this post are organized by irreps.

For $$SO(3)$$, the irreps are labeled by non-negative integers $$\ell = 0, 1, 2, \ldots$$. The $$\ell$$-th irrep has a carrier space of dimension $$2\ell + 1$$: the $$\ell = 0$$ irrep is the trivial representation (1D, scalars), the $$\ell = 1$$ irrep is the standard representation (3D, vectors), and higher $$\ell$$ correspond to increasingly complex transformation properties.

### Wigner-D Matrices

What are the concrete representation matrices for these irreps? For each degree $$\ell$$, the Wigner-D matrix $$D^{(\ell)}: SO(3) \to \mathbb{R}^{(2\ell+1) \times (2\ell+1)}$$ provides the representation matrix that acts on the $$(2\ell+1)$$-dimensional carrier space. We write $$D^{(\ell)}_{mm'}(R)$$ for the $$(m, m')$$-th entry, where both indices range from $$-\ell$$ to $$\ell$$.[^indexing]

The Wigner-D matrices satisfy the representation property: composing two rotations and then computing the representation matrix gives the same result as multiplying the individual representation matrices:

$$D^{(\ell)}(R_1 R_2) = D^{(\ell)}(R_1) D^{(\ell)}(R_2)$$

At each degree the Wigner-D matrix takes a specific form:
- $$D^{(0)}(R) = 1$$ for all rotations (scalars are invariant)
- $$D^{(1)}(R)$$ is the ordinary $$3 \times 3$$ rotation matrix, up to the ordering of the coordinates
- $$D^{(2)}(R)$$ is a $$5 \times 5$$ matrix that transforms the independent components of a traceless symmetric tensor

But what do these carrier spaces look like concretely? Spherical harmonics provide natural basis functions that span them.

---

## Spherical Harmonics and Spherical Tensors

### Spherical Harmonics

Representations tell us how features should transform; spherical harmonics tell us how to construct such features from geometry. Given two neighboring atoms, the network needs to encode the *direction* from one atom to the other. Spherical harmonics are functions on the unit sphere that do exactly this: they take a direction and return numbers with predictable rotation behavior. Evaluating them at the direction $$\hat{\mathbf{r}}_{ij}$$ between atoms $$i$$ and $$j$$ gives the network its first geometric features, and later layers build on them.

To build intuition, consider the simpler case of the circle first. The circular harmonics $$e^{im\phi} = \cos(m\phi) + i\sin(m\phi)$$ form a basis for functions on the circle $$S^1$$. Any function on the circle can be written as a sum of these basis functions (this is the Fourier series). Crucially, each circular harmonic has a simple transformation property under 2D rotations: turning it by angle $$\alpha$$ gives $$e^{im(\phi - \alpha)} = e^{-im\alpha}\,e^{im\phi}$$, so it is only multiplied by a number. Different values of $$m$$ transform independently.

Since our networks use real numbers, let us write the same property for the real part $$\cos(m\phi)$$. The turned wave at $$\phi$$ has the value that the original had at $$\phi - \alpha$$:

$$\cos\bigl(m(\phi - \alpha)\bigr) = \cos(m\alpha)\,\cos(m\phi) + \sin(m\alpha)\,\sin(m\phi)$$

The result is a mix of $$\cos(m\phi)$$ and $$\sin(m\phi)$$ with the same $$m$$, and no other frequency appears. So if we describe a pattern $$a\cos(m\phi) + b\sin(m\phi)$$ by its two coefficients, turning the pattern multiplies them by a matrix:

$$\begin{bmatrix} a \\ b \end{bmatrix} \mapsto \begin{bmatrix} \cos m\alpha & -\sin m\alpha \\ \sin m\alpha & \cos m\alpha \end{bmatrix} \begin{bmatrix} a \\ b \end{bmatrix}$$

This matrix is a representation of 2D rotations, one for each $$m \geq 1$$. For $$m = 0$$, the wave is constant and turning it changes nothing, which is the trivial representation.

The figure draws the first equation, one row for each $$m$$. On the left is the wave turned by $$\alpha$$. It equals the sum of the two waves next to it, which stay in place and only grow, shrink, and change sign as $$a = \cos m\alpha$$ and $$b = \sin m\alpha$$ change. On the right, the same two numbers are drawn as an arrow, and the matrix above turns this arrow by $$m\alpha$$. From here on, colors in the figures have one meaning: purple is positive, amber is negative, and a stronger color is a larger value.

{% include animation.liquid loading="lazy" path="assets/img/blog/eq_circle.webp" still="assets/img/blog/eq_circle-still.webp" alt="Three rows for m equal to one, two, and three. Each row shows a wave turned by alpha, an equals sign, a cosine wave scaled by a, a plus sign, and a sine wave scaled by b, with the values of a and b below. At the end of each row, a and b form an arrow that turns by m times alpha." caption="Turning a wave by \(\alpha\). Each wave is drawn as a radius that depends on the angle \(\phi\). In every row, the turned wave on the left equals \(a\) times the cosine wave plus \(b\) times the sine wave. When the wave turns once, its coefficient arrow \((a, b)\) turns \(m\) times." %}

**Spherical harmonics** extend this idea from the circle to the sphere. Circular harmonics form a basis for functions on $$S^1$$; spherical harmonics form a basis for functions on the unit sphere $$S^2$$. The analogy also preserves the key symmetry property: circular harmonics transform simply under 2D rotations, and spherical harmonics transform simply under 3D rotations.

The spherical harmonics $$Y_\ell^m$$ are special functions on the unit sphere $$S^2$$ that form a complete orthonormal basis.[^realsh] Each $$Y_\ell^m: S^2 \to \mathbb{R}$$ takes a direction and returns a real number. They are indexed by degree $$\ell \geq 0$$ and order $$-\ell \leq m \leq \ell$$, so for each degree $$\ell$$ there are $$2\ell + 1$$ spherical harmonics.

To draw such a function, start at the center and walk in the direction $$\hat{\mathbf{r}}$$ until the distance is $$\lvert Y_\ell^m(\hat{\mathbf{r}}) \rvert$$. Doing this for all directions gives a surface, and its color shows the sign of the function. This figure is the first of the two exceptions: the shapes turn only so that we can see them from all sides. The axes turn with them, and no function changes.

{% include animation.liquid loading="lazy" path="assets/img/blog/eq_harmonics.webp" still="assets/img/blog/eq_harmonics-still.webp" alt="A pyramid of sixteen three-dimensional shapes with purple and amber lobes, slowly turning together with a set of axes. One sphere for degree zero, three two-lobed shapes for degree one, five shapes for degree two, and seven for degree three, each with its formula. A small panel shows a direction sweeping over a two-lobed shape, with the distance to the surface marked." caption="Every real spherical harmonic up to degree three. Below each shape is its formula in the coordinates \((x, y, z)\) of the direction \(\hat{\mathbf{r}}\), up to a positive factor. A higher degree has more lobes, so it resolves finer differences in direction." %}

Each degree captures a different level of angular complexity:

| $$\ell$$ | Dim | Intuition |
|-------|-----|-----------|
| 0 | 1 | A single number that doesn't change under rotation (e.g., temperature, charge) |
| 1 | 3 | A direction in 3D space, which rotates like an arrow (e.g., velocity, electric field) |
| 2 | 5 | An orientation or anisotropy, which describes how something stretches along different axes (e.g., the direction-dependent part of polarizability or stress) |
| 3 | 7 | A more complex angular pattern with finer directional structure |

The $$\ell = 1$$ row has a concrete interpretation: the three degree-1 spherical harmonics are proportional to the Cartesian coordinates $$x$$, $$y$$, $$z$$ evaluated on the unit sphere. Specifically, $$Y_1^{-1} \propto y$$, $$Y_1^0 \propto z$$, and $$Y_1^1 \propto x$$. A type-1 feature vector $$(f_{-1}^{(1)}, f_0^{(1)}, f_1^{(1)})$$ is literally a 3D vector that rotates like an arrow. Note that ordering by $$m$$ lists its components as $$(y, z, x)$$, which is worth remembering when reading library code.

To build intuition for the $$\ell = 2$$ row, consider drawing a surface whose radius at each direction $$\hat{\mathbf{r}}$$ is determined by a constant plus a combination of type-2 spherical harmonics:

$$\rho(\hat{\mathbf{r}}) = 1 + \sum_{m=-2}^{2} f_m^{(2)}\, Y_2^m(\hat{\mathbf{r}})$$

When all type-2 coefficients are zero, $$\rho$$ is constant in every direction: a perfect sphere. Adding type-2 coefficients produces a quadrupolar, ellipsoid-like deformation, capturing directional stretching or compression. This radial expansion is not, in general, the exact equation of an ellipsoid. The sign and component choice determine whether the shape stretches along the $$z$$-axis (prolate), squashes along it (oblate), or stretches in another direction.

The figure keeps one term of the sum at a time. This is the second exception: nothing turns here, and the only thing that changes in each panel is the coefficient $$f_m^{(2)}$$.

{% include animation.liquid loading="lazy" path="assets/img/blog/eq_stretch.webp" still="assets/img/blog/eq_stretch-still.webp" alt="Five spheres in a row, each stretching and flattening along a different axis as the coefficient above it swings between positive and negative values." caption="The five ways to stretch a sphere. Each panel draws \(\rho(\hat{\mathbf{r}})\) as the distance from the center, for the coefficient written above it. The label below names the direction that is stretched when the coefficient is positive. With small coefficients the shapes are close to ellipsoids, but not exactly ellipsoids." %}

Any stretch in any tilted direction is a mix of these five. For example, polarizability is a symmetric $$3 \times 3$$ matrix with six independent numbers: one overall size of degree 0, and five numbers of degree 2 that describe the stretch.

The defining property of spherical harmonics is how they transform under rotations. When we rotate the direction by $$R \in SO(3)$$, the spherical harmonics of degree $$\ell$$ mix among themselves according to the Wigner-D matrix $$D^{(\ell)}(R)$$.

> **Spherical harmonic transformation.** If $$\hat{\mathbf{r}}$$ is a unit direction vector, evaluating a degree-$$\ell$$ spherical harmonic at the rotated direction $$R\hat{\mathbf{r}}$$ is equivalent to mixing the spherical harmonics at the original direction:
>
> $$Y_\ell^m(R\,\hat{\mathbf{r}}) = \sum_{m'=-\ell}^{\ell} D^{(\ell)}_{mm'}(R) \, Y_\ell^{m'}(\hat{\mathbf{r}})$$
>
> Rotating a spherical harmonic of degree $$\ell$$ produces a linear combination of *same-degree* harmonics. Spherical harmonics of different degrees never mix; they transform independently.[^physicsh]
{: .block-lemma }

Why do different degrees never mix? The spherical harmonics of degree $$\ell$$ are the homogeneous polynomials of degree $$\ell$$ in $$x, y, z$$ whose Laplacian is zero, restricted to the sphere. For example, $$xy$$ and $$x^2 - y^2$$ belong to degree 2. Rotating the coordinates changes neither the degree of a polynomial nor its Laplacian, so the result is again a combination of the same $$2\ell + 1$$ functions. The matrix of this combination respects the composition of rotations, so it is a representation, and we take it as our definition of $$D^{(\ell)}(R)$$. It is also an orthogonal matrix, because the spherical harmonics are orthonormal and rotations preserve integrals over the sphere.

For each degree $$\ell$$, the $$2\ell + 1$$ spherical harmonics $$\{Y_\ell^{-\ell}, Y_\ell^{-\ell+1}, \ldots, Y_\ell^{\ell}\}$$ span the $$(2\ell+1)$$-dimensional carrier space of the $$\ell$$-th irrep. We collect their values in a vector $$Y^{(\ell)}(\hat{\mathbf{r}}) = (Y_\ell^{-\ell}(\hat{\mathbf{r}}), \ldots, Y_\ell^{\ell}(\hat{\mathbf{r}}))^\top \in \mathbb{R}^{2\ell+1}$$, so that the rule above becomes $$Y^{(\ell)}(R\,\hat{\mathbf{r}}) = D^{(\ell)}(R)\,Y^{(\ell)}(\hat{\mathbf{r}})$$. Any linear combination of degree-$$\ell$$ spherical harmonics can be written as a vector of $$2\ell+1$$ coefficients $$\mathbf{c}$$, and when we turn the whole pattern by $$R$$, these coefficients transform by multiplication with the same Wigner-D matrix:

$$\mathbf{c}^\top Y^{(\ell)}(R^{-1}\hat{\mathbf{r}}) = \mathbf{c}^\top D^{(\ell)}(R)^\top\, Y^{(\ell)}(\hat{\mathbf{r}}) = \bigl(D^{(\ell)}(R)\,\mathbf{c}\bigr)^\top Y^{(\ell)}(\hat{\mathbf{r}})$$

Here, the turned pattern at $$\hat{\mathbf{r}}$$ has the value that the original had at $$R^{-1}\hat{\mathbf{r}}$$, just as on the circle, and the first equality uses that $$D^{(\ell)}(R)$$ is orthogonal.

Let us check this for $$Y_2^0$$, the stretch along $$z$$. By itself it uses only $$m = 0$$, so its five coefficients are $$\mathbf{e}_0 = (0, 0, 1, 0, 0)^\top$$. After turning it by $$R$$, the coefficients are $$\mathbf{c} = D^{(2)}(R)\,\mathbf{e}_0$$, which is the middle column of the matrix:

$$Y_2^0(R^{-1}\hat{\mathbf{r}}) = \sum_{m=-2}^{2} c_m\, Y_2^m(\hat{\mathbf{r}}), \qquad \mathbf{c} = D^{(2)}(R)\,\mathbf{e}_0$$

The animation goes through these two equations from top to bottom. The matrix turns $$\mathbf{e}_0$$ into five numbers. Each number multiplies one of the five basic stretches, and we add them to a sphere one after another. After the fifth, the sum on the left is the turned shape on the right. Then $$R$$ keeps changing. The matrix and the five numbers change with it, and the two sides stay equal.

{% include animation.liquid loading="lazy" path="assets/img/blog/eq_mix.webp" still="assets/img/blog/eq_mix-still.webp" alt="Top: an upright stretched sphere, and a five by five matrix whose middle column is outlined, multiplied by a vector with a single nonzero entry, which gives five numbers. Middle: five slightly stretched spheres joined by plus signs, each with one of these numbers. Bottom: a plain sphere that changes shape as the five terms are added, until it equals the tilted shape on the right. Then the shape turns while the matrix and the numbers change." caption="A turned \(Y_2^0\) as a sum of the five harmonics of degree two. Top: \(D^{(2)}(R)\) times \(\mathbf{e}_0\) picks the outlined column, and this gives the five coefficients \(c_m\). Middle: each term \(c_m Y_2^m\), drawn as a change of a sphere. Bottom left: the terms added up. Bottom right: \(Y_2^0\) turned by \(R\), with its long axis along the dark rod. The squares of the five coefficients always add up to one, because \(D^{(2)}(R)\) is orthogonal." %}

In equivariant neural networks, spherical harmonics encode directional information between atoms: evaluating them at the direction from atom $$i$$ to atom $$j$$ gives an equivariant geometric feature that the network can process.

### Spherical Tensors

With spherical harmonics providing our basis, we can now define the feature vectors used in equivariant neural networks.

> **Spherical tensor.** A spherical tensor[^sphericaltensor] of degree $$\ell$$ is a $$(2\ell+1)$$-dimensional vector $$\mathbf{f}^{(\ell)} \in \mathbb{R}^{2\ell+1}$$ that transforms under rotation $$R$$ according to the Wigner-D matrix:
>
> $$\mathbf{f}^{(\ell)} \mapsto D^{(\ell)}(R) \, \mathbf{f}^{(\ell)}$$
>
> The carrier space is $$\mathbb{R}^{2\ell+1}$$, the space of coefficients of the degree-$$\ell$$ spherical harmonics. The components are indexed by order $$m \in \{-\ell, \ldots, \ell\}$$, mirroring the spherical harmonic indices.
{: .block-definition }

Spherical tensors live in the carrier spaces of $$SO(3)$$ irreps, the same spaces spanned by spherical harmonics of each degree. Layers that operate on these features are therefore called spherical equivariant layers. A natural example is the vector $$Y^{(\ell)}(\hat{\mathbf{r}})$$ of all degree-$$\ell$$ spherical harmonics evaluated at a direction $$\hat{\mathbf{r}}$$.

Modern equivariant networks maintain features as direct sums of spherical tensors of multiple degrees. A direct sum (denoted $$\oplus$$) concatenates vectors that transform independently, with each block carrying its own transformation rule:

$$\mathbf{f} = \mathbf{f}^{(0)} \oplus \mathbf{f}^{(1)} \oplus \mathbf{f}^{(2)} \oplus \cdots \oplus \mathbf{f}^{(L)}$$

where $$L$$ is the maximum degree used in the network. The stacked energy and force from before is the case $$\mathbf{f}^{(0)} \oplus \mathbf{f}^{(1)}$$. Each component $$\mathbf{f}^{(\ell)}$$ may have multiple "channels": for instance, we might have 64 independent type-1 vectors at each node, giving a type-1 feature of shape $$(3, 64)$$. The total feature at a node is the concatenation of all these components, and under rotation, each component transforms independently according to its type.

This multi-type structure is essential for expressivity. A readout using only invariant scalars cannot directly output a vector. It can still predict an invariant energy whose negative coordinate gradient gives equivariant forces. Type-1 features alone would limit the model's ability to represent more complex angular dependencies. Including multiple types up to a maximum degree $$L$$ lets the model represent rich angular functions while maintaining exact equivariance.

---

## Clebsch-Gordan Tensor Products

Neural network layers need to combine features, such as a node representation with edge geometry. Equivariant layers need this combination to preserve transformation laws. The Clebsch-Gordan tensor product is the operation that does so.

Think of the layer as operating on features organized by type: type-0 scalars, type-1 vectors, type-2 tensors, and so on. A standard MLP would destroy this structure. An equivariant linear layer preserves it, but it can only mix the channels within each type. This follows from Schur's lemma: a matrix $$A$$ with $$A\,D^{(\ell_1)}(R) = D^{(\ell_2)}(R)\,A$$ for every rotation is zero when $$\ell_1 \neq \ell_2$$, and a multiple of the identity when $$\ell_1 = \ell_2$$. For example, no linear layer can turn a direction into a scalar. To move information across types, we need to multiply two features. The equivariant way to do this is a CG tensor product: it takes multi-type features, mixes contributions across types according to the CG coefficients, and produces a new multi-type feature.

### The Idea

The ordinary tensor product of two spherical tensors is already equivariant, but its output space is *not* organized as a direct sum of irreps. The Clebsch-Gordan (CG) tensor product fixes that organization problem by applying a change of basis that splits the tensor product space into irreducible components.

The construction has three steps:
1. The naive tensor product gives a valid equivariant representation, but it's reducible
2. A change-of-basis transformation can decompose this into a direct sum of irreps
3. The CG coefficients define exactly this change of basis

This is the same situation as the mixed energy and force from before, where the scalar and the vector were hidden until we found the right basis.

### The Naive Tensor Product

Consider two spherical tensors $$\mathbf{x}^{(\ell_1)}$$ and $$\mathbf{y}^{(\ell_2)}$$ of types $$\ell_1$$ and $$\ell_2$$. Recall that a type-$$\ell$$ feature has $$2\ell + 1$$ components, indexed by order $$m$$ ranging from $$-\ell$$ to $$\ell$$. We write $$x^{(\ell_1)}_{m_1}$$ for the $$m_1$$-th component of $$\mathbf{x}^{(\ell_1)}$$.

The tensor product $$\otimes$$ computes all pairwise products of their components:

$$(\mathbf{x}^{(\ell_1)} \otimes \mathbf{y}^{(\ell_2)})_{m_1, m_2} = x^{(\ell_1)}_{m_1} \cdot y^{(\ell_2)}_{m_2}$$

This produces a $$(2\ell_1 + 1) \times (2\ell_2 + 1)$$-dimensional object. For example, combining two type-1 vectors ($$\ell_1 = \ell_2 = 1$$, each with 3 components) gives $$3 \times 3 = 9$$ values.

Let us look at these nine values for two vectors $$\mathbf{x}$$ and $$\mathbf{y}$$, drawn as arrows. We can reach the tip of $$\mathbf{x}$$ by walking along axis 1, then axis 2, then axis 3. The three steps are its coordinates $$x_1, x_2, x_3$$, and $$\mathbf{y}$$ has three steps of its own. Multiplying every step of $$\mathbf{x}$$ with every step of $$\mathbf{y}$$ fills a $$3 \times 3$$ table:

{% include animation.liquid loading="lazy" path="assets/img/blog/eq_table.webp" still="assets/img/blog/eq_table-still.webp" alt="Two dark arrows in a frame of three numbered axes, each with a colored path of three steps leading to its tip. Between them, a three by three table is filled cell by cell while the matching step of each arrow is highlighted. Then the arrows turn and every number changes." caption="From two arrows to nine products. The colored path to the tip of each arrow shows its steps along axes 1, 2, and 3. The same three numbers are listed on the left of the table for \(\mathbf{x}\) and on top for \(\mathbf{y}\). The cell in row \(a\) and column \(b\) is \(x_a y_b\). Then we turn both arrows by the same \(R\). The axes stay, so the steps change, and with them all nine products." %}

What do these products mean? To see it, lay the two arrows flat in the plane of axes 1 and 2, so that the table has only four cells. Each cell is a rectangle, with a step of $$\mathbf{x}$$ as one side and a step of $$\mathbf{y}$$ as the other:

{% include animation.liquid loading="lazy" path="assets/img/blog/eq_area.webp" still="assets/img/blog/eq_area-still.webp" alt="Left: two dark arrows in a plane with two numbered axes. Right: a two by two table whose cells are rectangles, filled one by one. The rectangle of the cell in row 1, column 2 moves into the plane, and the rectangle of the mirrored cell is cut away from it. What remains leans over until it is the parallelogram with the two arrows as sides. Then the arrows turn. The four rectangles change, but the area of the parallelogram stays the same." caption="Each product is the area of a rectangle. Take the rectangle \(x_1 y_2\) and remove the area of the mirrored one, \(x_2 y_1\). What is left has the same area as the parallelogram with the two arrows as sides. When the arrows turn, all four cells change, but this area does not." %}

The cells form two meaningful combinations:

- **The diagonal tells how well the arrows line up.** Its cells multiply steps along the same axis. Their sum $$x_1 y_1 + x_2 y_2$$ is the dot product. It is zero when the arrows are at right angles. If $$\mathbf{x}$$ is a force and $$\mathbf{y}$$ is a displacement, it is the work done by the force.
- **Mirrored cells tell how far the arrows open up.** They multiply steps at right angles to each other. Their difference $$x_1 y_2 - x_2 y_1$$ is the area between the arrows, with a minus sign if $$\mathbf{y}$$ is clockwise from $$\mathbf{x}$$. It is zero when the arrows are parallel. If $$\mathbf{x}$$ is a lever arm and $$\mathbf{y}$$ is a force, it is the torque.

Neither number changes when the arrows turn together in the plane. The two combinations that are left, $$x_1 y_1 - x_2 y_2$$ and $$x_1 y_2 + x_2 y_1$$, do change. They turn twice as fast as the arrows, just like the pattern $$m = 2$$ on the circle. In three dimensions, there are three mirrored pairs, one for each pair of axes, and their differences are the three components of the cross product $$\mathbf{x} \times \mathbf{y}$$.

How does this tensor product transform under rotation? When both inputs are rotated, the outer product matrix transforms by left- and right-multiplication with Wigner-D matrices:

$$\mathbf{x}^{(\ell_1)} \otimes \mathbf{y}^{(\ell_2)} \;\mapsto\; D^{(\ell_1)}(R)\,\bigl(\mathbf{x}^{(\ell_1)} \otimes \mathbf{y}^{(\ell_2)}\bigr)\,D^{(\ell_2)}(R)^\top$$

For the two arrows, this says that the table $$\mathbf{x}\mathbf{y}^\top$$ becomes $$R\,\mathbf{x}\mathbf{y}^\top R^\top$$.

To treat this as a single feature vector (which is more natural for neural networks), we vectorize the matrix, stacking its columns into a vector $$\operatorname{vec}(\mathbf{x}^{(\ell_1)} \otimes \mathbf{y}^{(\ell_2)})$$ of dimension $$(2\ell_1+1)(2\ell_2+1)$$. Using the standard identity $$\operatorname{vec}(ABC) = (C^\top \otimes A)\,\operatorname{vec}(B)$$ for the Kronecker product $$\otimes$$, the transformation rule becomes:

$$\begin{aligned}
R \cdot \operatorname{vec}(\mathbf{x}^{(\ell_1)} \otimes \mathbf{y}^{(\ell_2)})
&= \underbrace{\bigl(D^{(\ell_2)}(R) \otimes D^{(\ell_1)}(R)\bigr)}_{\text{new group representation}}\;\operatorname{vec}(\mathbf{x}^{(\ell_1)} \otimes \mathbf{y}^{(\ell_2)})
\end{aligned}$$

The Kronecker product $$D^{(\ell_2)}(R) \otimes D^{(\ell_1)}(R)$$ is a new, larger representation matrix of dimension $$(2\ell_1+1)(2\ell_2+1)$$. This is still a valid equivariant representation, since it respects the group structure, but it is reducible whenever both degrees are at least 1: it can be decomposed into smaller, independent blocks.

### The Change-of-Basis Solution

The vectorized tensor product's components do not transform independently by type; they are mixed by the large Kronecker-product matrix. For neural-network layers, we want features organized as a direct sum of irreps, where each block transforms by its own Wigner-D matrix.

For our two arrows, we can find these blocks by hand, using the same combinations of cells as before:

$$
\begin{aligned}
\mathbf{x}\mathbf{y}^\top ={}& \underbrace{\tfrac{1}{3}(\mathbf{x} \cdot \mathbf{y})\,I}_{\text{degree 0}} + \underbrace{\tfrac{1}{2}\bigl(\mathbf{x}\mathbf{y}^\top - \mathbf{y}\mathbf{x}^\top\bigr)}_{\text{degree 1}} \\
&+ \underbrace{\tfrac{1}{2}\bigl(\mathbf{x}\mathbf{y}^\top + \mathbf{y}\mathbf{x}^\top\bigr) - \tfrac{1}{3}(\mathbf{x} \cdot \mathbf{y})\,I}_{\text{degree 2, called } S}
\end{aligned}
$$

Each of the three tables describes an object that we can draw in the same axes.

- **Degree 0 is a ball.** The table holds one number, the average of the diagonal. The diagonal adds up to the dot product $$\mathbf{x} \cdot \mathbf{y}$$, so this number never changes when the vectors turn. Its representation is $$D^{(0)}(R) = 1$$.
- **Degree 1 is an arrow.** The table compares each cell with its mirror image across the diagonal, so only three of its cells are independent. The cells (2,3), (3,1), and (1,2) are the steps of the arrow $$\frac{1}{2}\,\mathbf{x} \times \mathbf{y}$$ along axes 1, 2, and 3. This arrow is perpendicular to both vectors, and its length is the area of the triangle between them. It turns by the same $$R$$ as the vectors, which is $$D^{(1)}(R)$$ up to the ordering of the coordinates.
- **Degree 2 is a stretch.** What is left is symmetric, and its diagonal adds up to zero, so it has five independent numbers. It deforms a ball: in the direction of a unit vector $$\hat{\mathbf{n}}$$, the surface moves in proportion to $$\hat{\mathbf{n}}^\top S\,\hat{\mathbf{n}}$$. Along axis 1, this is simply the cell (1,1). When the vectors turn, $$S$$ becomes $$R S R^\top$$. This turns the stretch, and it multiplies its five numbers by $$D^{(2)}(R)$$.

In the figure, each table sits below its term in the equation and above the object that it describes:

{% include animation.liquid loading="lazy" path="assets/img/blog/eq_pieces.webp" still="assets/img/blog/eq_pieces-still.webp" alt="Top: the equation. Below it, a three by three table of numbers equal to the sum of three other tables, which appear one by one. Bottom: the object for each table, drawn in the same three numbered axes: two arrows, a ball, one arrow with a colored path to its tip, and a stretched ball. Then everything turns, and only the degree 0 table and its ball stay the same." caption="The table \(\mathbf{x}\mathbf{y}^\top\) as a sum of three tables. The outlined cells can be read off the object below. For the ball and the stretch, they are the colors where axes 1, 2, and 3 come out of the surface: purple where it is pushed out and amber where it is pulled in. For the arrow, they are the three steps to its tip. Then \(\mathbf{x}\) and \(\mathbf{y}\) turn by \(R\), and the bottom line says what happens to each part." %}

The same can be done for any two types. Representation theory guarantees that any reducible representation of $$SO(3)$$ can be block-diagonalized by a change of basis. There exists an orthogonal change-of-basis matrix $$\mathbf{C}$$, the same for all rotations, such that:

$$\begin{aligned}
& R \cdot \operatorname{vec}(\mathbf{x}^{(\ell_1)} \otimes \mathbf{y}^{(\ell_2)}) \\[4pt]
&\quad= \mathbf{C}^{-1}\begin{bmatrix} D^{(\ell'_1)}(R) & 0 & 0 & \cdots \\ 0 & D^{(\ell'_2)}(R) & 0 & \cdots \\ 0 & 0 & D^{(\ell'_3)}(R) & \cdots \\ \vdots & \vdots & \vdots & \ddots \end{bmatrix} \mathbf{C}\;\operatorname{vec}(\mathbf{x}^{(\ell_1)} \otimes \mathbf{y}^{(\ell_2)})
\end{aligned}$$

where the output degrees $$\ell'$$ range from $$\lvert\ell_1 - \ell_2\rvert$$ to $$\ell_1 + \ell_2$$, each appearing exactly once. For our $$\ell_1 = \ell_2 = 1$$ example, the 9D tensor product decomposes into $$D^{(0)} \oplus D^{(1)} \oplus D^{(2)}$$ (dimensions $$1 + 3 + 5 = 9$$).

This motivates the definition of the Clebsch-Gordan (CG) tensor product $$\otimes_{\text{cg}}$$, which applies the change of basis directly:

$$\operatorname{vec}(\mathbf{x}^{(\ell_1)} \otimes_{\text{cg}} \mathbf{y}^{(\ell_2)}) \;=\; \mathbf{C}\;\operatorname{vec}(\mathbf{x}^{(\ell_1)} \otimes \mathbf{y}^{(\ell_2)})$$

Because $$\mathbf{C}$$ absorbs the change of basis, the CG tensor product transforms by the block-diagonal matrix directly, and each output block is a spherical tensor that transforms by a single Wigner-D matrix:

$$\begin{aligned}
& R \cdot \operatorname{vec}(\mathbf{x}^{(\ell_1)} \otimes_{\text{cg}} \mathbf{y}^{(\ell_2)}) \\[4pt]
&\quad= \begin{bmatrix} D^{(\ell'_1)}(R) & 0 & 0 & \cdots \\ 0 & D^{(\ell'_2)}(R) & 0 & \cdots \\ 0 & 0 & D^{(\ell'_3)}(R) & \cdots \\ \vdots & \vdots & \vdots & \ddots \end{bmatrix} \operatorname{vec}(\mathbf{x}^{(\ell_1)} \otimes_{\text{cg}} \mathbf{y}^{(\ell_2)})
\end{aligned}$$

The figure compares the two for our arrows $$\mathbf{x}$$ and $$\mathbf{y}$$. On each side, a matrix that depends on $$R$$ multiplies the nine products and gives the nine products of the turned arrows. On the left are the original products, and on the right are the same products after multiplying by $$\mathbf{C}$$. To keep the labels short, the figure omits $$\operatorname{vec}$$:

{% include animation.liquid loading="lazy" path="assets/img/blog/eq_blocks.webp" still="assets/img/blog/eq_blocks-still.webp" alt="Left: a full nine by nine grid of changing purple and amber cells times a column of nine cells equals another column. Right: a grid with nonzero cells only inside three diagonal blocks of size one, three, and five, times a column split into the same groups. The first cell of the column stays the same during the turn." caption="What a rotation \(R\) does to the nine products. Left: in the original order, any entry of the matrix can be nonzero, so every product mixes with every other. Right: after the change of basis \(C\), the same rotation has three blocks, one for each degree. Each block acts only on its own part of the column. The degree 0 product never changes. The entries inside the blocks change with \(R\), but the zeros outside never do." %}

This is the format the network needs: a direct sum of irreps with independently transforming blocks. The entries of $$\mathbf{C}$$ are the Clebsch-Gordan coefficients $$C_{(\ell_1, m_1),(\ell_2, m_2)}^{(\ell, m)}$$, where the subscript specifies the two input components and the superscript specifies the output component. They are fixed numbers, computed once and never trained.

> **CG tensor product (component form).** The CG tensor product combines two spherical tensors into a direct sum of irreps:
>
> $$(\mathbf{x}^{(\ell_1)} \otimes_{\text{cg}} \mathbf{y}^{(\ell_2)})^{(\ell)}_m = \sum_{m_1=-\ell_1}^{\ell_1} \sum_{m_2=-\ell_2}^{\ell_2} C_{(\ell_1, m_1),(\ell_2, m_2)}^{(\ell, m)} \, x^{(\ell_1)}_{m_1} \, y^{(\ell_2)}_{m_2}$$
>
> The output degrees range from $$\lvert\ell_1 - \ell_2\rvert$$ to $$\ell_1 + \ell_2$$. Each output block is a spherical tensor that transforms by its own Wigner-D matrix.
{: .block-definition }

> **Example: $$\ell_1 = \ell_2 = 1$$.** For two vectors, the CG tensor product decomposes the $$3 \times 3 = 9$$ components into three irreps:
> - A type-0 (1D scalar): the dot product $$\mathbf{x} \cdot \mathbf{y}$$, up to a constant factor[^norm]
> - A type-1 (3D vector): the cross product $$\mathbf{x} \times \mathbf{y}$$, up to a constant factor
> - A type-2 (5D): the traceless symmetric outer product
{: .block-example }

This is what allows us to stack multiple layers while maintaining equivariance throughout.

### Computational Considerations

CG tensor products are expensive. There are about $$L^3$$ allowed combinations of two input types and an output type, and each has a block of coefficients with about $$L^3$$ entries. A naive implementation therefore has complexity $$O(L^6)$$ where $$L$$ is the maximum degree, which becomes prohibitive for large $$L$$.

Modern implementations reduce the complexity to $$O(L^3)$$ by aligning features with edge vectors, which reduces $$SO(3)$$ operations to simpler $$SO(2)$$ operations, as introduced by eSCN ([Passaro & Zitnick, 2023](#ref-passaro2023)). The idea uses equivariance itself: we are free to rotate everything, compute the message, and rotate back. In a message, one of the two inputs is the direction of an edge, $$Y^{(\ell)}(\hat{\mathbf{r}}_{ij})$$. So for each edge, we choose the rotation $$R$$ that places the edge on the $$z$$-axis, where every spherical harmonic with $$m \neq 0$$ is zero. The figure applies this $$R$$ step by step and shows all the numbers $$Y_\ell^m(R\,\hat{\mathbf{r}}_{ij})$$:

{% include animation.liquid loading="lazy" path="assets/img/blog/eq_align.webp" still="assets/img/blog/eq_align-still.webp" alt="Left: an arrow from atom i to atom j turns until it lies on the vertical z axis. Right: sixteen bars for the harmonics of degrees zero to three. As the arrow reaches the axis, all bars shrink to zero except the middle bar of each degree." caption="Turning the edge from atom \(i\) to atom \(j\) onto the \(z\) axis. Each bar is one number \(Y_\ell^m(R\,\hat{\mathbf{r}}_{ij})\). When the edge lies on the axis, only the bar with \(m = 0\) survives in each degree." %}

With a single nonzero component per degree, most of the sum disappears, and an output of order $$m$$ depends only on inputs of order $$m$$ and $$-m$$. For each order, what remains is a learned linear map from input degrees to output degrees, which costs $$O(L^2)$$. With $$O(L)$$ orders, the total is $$O(L^3)$$. Rotating the features into the edge frame and back also costs $$O(L^3)$$, because each $$D^{(\ell)}(R)$$ acts only on its own degree.

---

## General Architectural Framework

These components define one complete neural-network layer.

### Building Blocks

Most modern equivariant architectures for 3D atomic systems share the same framework. The input is a set of atoms indexed by $$i = 1, \ldots, N$$, each with a 3D position $$\mathbf{r}_i \in \mathbb{R}^3$$ and an atom type. The output might be a scalar property such as energy, vector quantities such as forces, or more complex tensorial properties.

The network begins by embedding atom types into type-0 (scalar) features. This resembles word embeddings in NLP, except the resulting features are rotation-invariant.

The geometric information enters through the edges of the graph: for each pair of neighboring atoms $$i$$ and $$j$$, we compute the relative position vector, its length, and its direction. The direction is encoded using spherical harmonics, providing an equivariant representation of the edge geometry.

The core of the network consists of equivariant message passing layers. In each layer, node features are updated by aggregating information from neighboring nodes. Let $$\mathbf{h}_j^{(\ell)}$$ denote the type-$$\ell$$ spherical tensor at node $$j$$, with distance $$r_{ij} = \lVert \mathbf{r}_j - \mathbf{r}_i \rVert$$ and direction $$\hat{\mathbf{r}}_{ij} = (\mathbf{r}_j - \mathbf{r}_i) / r_{ij}$$ for each neighboring pair.

> **Equivariant message.** The type-$$\ell$$ part of the message from node $$j$$ to node $$i$$ is:
>
> $$\mathbf{m}_{ij}^{(\ell)} = \sum_{\ell_{\text{in}},\, \ell_f} W^{(\ell_{\text{in}}, \ell_f, \ell)}(r_{ij}) \left( \mathbf{h}_j^{(\ell_{\text{in}})} \otimes_{\text{cg}} Y^{(\ell_f)}(\hat{\mathbf{r}}_{ij}) \right)^{(\ell)}$$
>
> $$Y^{(\ell_f)}(\hat{\mathbf{r}}_{ij})$$ encodes the edge direction as a degree-$$\ell_f$$ spherical harmonic (the "filter" degree), $$\otimes_{\text{cg}}$$ combines neighbor features with this directional encoding, and $$W(r_{ij})$$ is a learnable radial function, which is rotation-invariant because it depends only on distance, not direction. With several channels, $$W(r_{ij})$$ is a matrix that mixes them. The sum runs over the pairs with $$\lvert \ell_{\text{in}} - \ell_f \rvert \leq \ell \leq \ell_{\text{in}} + \ell_f$$.
{: .block-definition }

Under a rotation, the neighbor feature and the filter are each multiplied by their own Wigner-D matrix, and the CG tensor product turns this into a single $$D^{(\ell)}(R)$$ in front. This matrix is the same for every term, so the whole message transforms as a type-$$\ell$$ spherical tensor, for any choice of the weights.

The filter degree $$\ell_f$$ decides which types can exchange information. A filter of degree 0 carries no direction, so each type stays where it is, while higher filter degrees connect more types:

{% include figure.liquid loading="eager" path="assets/img/blog/eq_wiring.svg" alt="Three wiring diagrams between input degrees zero to three on the left and output degrees zero to three on the right. With filter degree zero the lines are horizontal. With filter degrees one and two, each input connects to a wider range of outputs." class="img-fluid rounded" zoomable=true caption="Each line is an allowed product. It goes from the input degree \(\ell_{\text{in}}\) on the left to an output degree \(\ell\) on the right that satisfies the rule at the top, with degree 0 in the first row and degree 3 in the last. Dark lines are the paths into degree 1. (a) A filter of degree 0 carries no direction, and each degree stays where it is. (b) A filter of degree 1 connects neighboring degrees. A scalar can only become a vector. (c) A filter of degree 2 reaches further." %}

The messages are then summed over all neighbors $$\mathcal{N}(i)$$ to give $$\mathbf{m}_i^{(\ell)} = \sum_{j \in \mathcal{N}(i)} \mathbf{m}_{ij}^{(\ell)}$$, which updates the node features. Summation is a natural choice for aggregation because it commutes with rotation.

What does an atom learn from one such layer? If every neighbor starts with the same scalar and we ignore the distances, atom $$i$$ receives one vector for each degree:

$$\mathbf{m}_i^{(\ell)} = \sum_{j \in \mathcal{N}(i)} Y^{(\ell)}(\hat{\mathbf{r}}_{ij})$$

We can use these numbers as the coefficients of a pattern on the sphere around the atom, $$\sum_{\ell} \mathbf{m}_i^{(\ell)} \cdot Y^{(\ell)}(\hat{\mathbf{r}})$$, which shows what the atom knows about its neighbors. In the figure, the bars are the numbers $$\mathbf{m}_i^{(\ell)}$$, and the shape above them is the pattern that they describe. When we turn the neighbors by $$R$$, each group of bars is multiplied by its own $$D^{(\ell)}(R)$$, and so the pattern turns by $$R$$ as well:

{% include animation.liquid loading="lazy" path="assets/img/blog/eq_neighbors.webp" still="assets/img/blog/eq_neighbors-still.webp" alt="Three panels with the same three teal neighbors turning around a center. With degrees up to one the central shape is a rounded blob. With degrees up to two it is elongated. With degrees up to four it has one clear lobe pointing at each neighbor. Below each shape, bars show the four, nine, or twenty-five numbers that describe it." caption="What atom \(i\), at the center, receives from its neighbors \(j = 1, 2, 3\) (teal) in the first layer. The distance from the center is the size of the pattern in that direction, scaled separately in each panel, and amber marks negative values. With degrees up to 1, the atom knows only the average direction. With degrees up to 4, it can tell the three neighbors apart." %}

This is why networks carry higher degrees: a larger $$L$$ gives a sharper view of the directions around each atom.

### Nonlinearities and Output

Nonlinear activations require care. Applying a pointwise nonlinearity such as ReLU directly to the components of a type-$$\ell$$ feature (for $$\ell > 0$$) breaks equivariance, because the nonlinearity does not commute with the Wigner-D rotation matrices. Several workarounds preserve the rotation law.

The simplest approach is to apply nonlinearities only to type-0 (scalar) features, which are invariant and can be processed with any standard activation function. For higher-type features, we then use only linear transformations. Note that the CG tensor product in the message does not make up for this: the filter $$Y^{(\ell_f)}(\hat{\mathbf{r}}_{ij})$$ does not depend on the features, so the message is nonlinear in the positions but linear in $$\mathbf{h}_j$$.

A more expressive approach is gated nonlinearity. A scalar quantity $$s$$ gates the feature:

$$\mathbf{h}^{(\ell)} \leftarrow \sigma(s) \cdot \mathbf{h}^{(\ell)}$$

where $$\sigma$$ is a standard activation function such as sigmoid or SiLU. The scalar $$s$$ can be a type-0 feature produced by the same layer, or the norm $$\lVert\mathbf{h}^{(\ell)}\rVert$$ of the feature itself. This preserves equivariance because $$s$$ is rotation-invariant in both cases, and multiplying by a scalar preserves the transformation properties. Another option is to multiply features with each other through a CG tensor product, which is nonlinear in the features.

The output layer depends on the target quantity. For invariant quantities such as total energy, the model uses type-0 features and sums over atoms to obtain one scalar. For equivariant quantities such as atomic forces, the model can either use type-1 features directly or compute forces as the negative gradient of the predicted energy: $$\mathbf{F}_i = -\nabla_{\mathbf{r}_i} E$$. The gradient approach guarantees conservative forces for molecular dynamics, but it requires backpropagation through the energy prediction.

---

## Modern Architectures

The mathematical framework above is the common language behind many 3D atomic neural networks. Representative architectures differ mainly in how they trade expressivity, computational cost, and implementation complexity.

- **Tensor Field Networks** (<span id="cite-thomas2018"></span>[Thomas et al., 2018](#ref-thomas2018)) made the basic recipe explicit: spherical tensor features, spherical-harmonic filters on edges, radial functions, and CG tensor products. This is the cleanest reference point for the algebra in this post.
- **NequIP** (<span id="cite-batzner2022"></span>[Batzner et al., 2022](#ref-batzner2022)) used equivariant message passing for interatomic potentials, with energies as invariant outputs and forces obtained from the energy gradient. Its main contribution was showing that rotational equivariance improves data efficiency for molecular force fields.
- **MACE** (<span id="cite-batatia2022"></span>[Batatia et al., 2022](#ref-batatia2022)) emphasized higher-order equivariant message passing. Instead of treating interactions as only pairwise messages, it multiplies the summed messages with each other through CG tensor products to build features that capture many-body correlations more directly.
- **Equiformer** (<span id="cite-liao2023"></span>[Liao & Smidt, 2023](#ref-liao2023)) combined equivariant tensor features with transformer-style attention. The attention weights decide how strongly neighboring atoms interact, while the feature updates still respect the rotation law.
- **eSCN** (<span id="cite-passaro2023"></span>[Passaro & Zitnick, 2023](#ref-passaro2023)) reduced expensive $$SO(3)$$ operations to cheaper edge-aligned $$SO(2)$$ computations. Its main contribution is computational: make high-degree spherical features practical at larger scale.

The shared constraint is the same across these models: each local update must mix features without breaking their prescribed rotation behavior.

For broader treatments, see Tang's spherical equivariant transformer guide (<span id="cite-tang2025"></span>[Tang, 2025](#ref-tang2025)), Bekkers' geometric deep learning lectures (<span id="cite-bekkers2024"></span>[Bekkers, 2024](#ref-bekkers2024)), and Duval et al.'s survey of geometric GNNs for atomic systems (<span id="cite-duval2023"></span>[Duval et al., 2023](#ref-duval2023)).

---

## References

- <span id="ref-thomas2018"></span>Thomas, N., et al. (2018). Tensor Field Networks. [arXiv:1802.08219](https://arxiv.org/abs/1802.08219). <a href="#cite-thomas2018" class="reversefootnote" role="doc-backlink">↩</a>
- <span id="ref-batzner2022"></span>Batzner, S., et al. (2022). E(3)-equivariant graph neural networks for data-efficient and accurate interatomic potentials. [Nature Communications](https://doi.org/10.1038/s41467-022-29939-5). <a href="#cite-batzner2022" class="reversefootnote" role="doc-backlink">↩</a>
- <span id="ref-batatia2022"></span>Batatia, I., et al. (2022). MACE: Higher Order Equivariant Message Passing Neural Networks. [NeurIPS 2022](https://proceedings.neurips.cc/paper_files/paper/2022/hash/4a36c3c51af11ed9f34615b81edb5bbc-Abstract-Conference.html). <a href="#cite-batatia2022" class="reversefootnote" role="doc-backlink">↩</a>
- <span id="ref-liao2023"></span>Liao, Y.-L. & Smidt, T. (2023). Equiformer: Equivariant Graph Attention Transformer for 3D Atomistic Graphs. [ICLR 2023](https://openreview.net/forum?id=KwmPfARgOTD). <a href="#cite-liao2023" class="reversefootnote" role="doc-backlink">↩</a>
- <span id="ref-passaro2023"></span>Passaro, S. & Zitnick, C. L. (2023). Reducing SO(3) Convolutions to SO(2) for Efficient Equivariant GNNs. [ICML 2023](https://proceedings.mlr.press/v202/passaro23a.html). <a href="#cite-passaro2023" class="reversefootnote" role="doc-backlink">↩</a>
- <span id="ref-tang2025"></span>Tang, S. (2025). A Complete Guide to Spherical Equivariant Graph Transformers. [arXiv:2512.13927](https://arxiv.org/abs/2512.13927). <a href="#cite-tang2025" class="reversefootnote" role="doc-backlink">↩</a>
- <span id="ref-bekkers2024"></span>Bekkers, E. (2024). Geometric Deep Learning Lecture Series. [UvA](https://uvagedl.github.io/). <a href="#cite-bekkers2024" class="reversefootnote" role="doc-backlink">↩</a>
- <span id="ref-duval2023"></span>Duval, A., et al. (2023). A Hitchhiker's Guide to Geometric GNNs for 3D Atomic Systems. [arXiv:2312.07511](https://arxiv.org/abs/2312.07511). <a href="#cite-duval2023" class="reversefootnote" role="doc-backlink">↩</a>

---

[^translation]: Translations are handled by using only relative positions $$\mathbf{r}_{ij}$$, which do not change when the whole molecule is shifted. Networks that also respect reflections, such as NequIP, store one more label (parity) alongside the degree.

[^carrier]: There does not seem to be a universally agreed-upon terminology for the vector space on which a group representation acts. Different authors use "carrier space," "representation space," or simply "the space $$V$$." I use "carrier space" throughout this post to emphasize that this is the space that "carries" the group action, i.e., the space whose elements get transformed by the representation matrices.

[^irreps]: The term "irreps" is short for "irreducible representations," i.e., representations that cannot be decomposed into smaller independent blocks. They are the atomic building blocks from which all representations can be constructed. In some of the literature, features built from irreps are called "irreps features" and the corresponding layers "irreps-based equivariant layers." Textbooks usually define an irreducible representation as one with no smaller subspace that the group maps to itself. For finite-dimensional continuous representations of $$SO(3)$$, the two definitions agree.

[^realsh]: We use real spherical harmonics here, which are real-valued linear combinations of the complex spherical harmonics. Most equivariant neural network libraries use real spherical harmonics because they avoid complex arithmetic while maintaining all the essential transformation properties. The Wigner-D matrices in this post are the real versions, too.

[^indexing]: Throughout this post, subscript indices on a matrix symbol denote its entries (e.g., $$D^{(\ell)}_{mm'}(R)$$ is the $$(m, m')$$-th entry of $$D^{(\ell)}(R)$$), and subscript indices on a vector symbol denote its components (e.g., $$x^{(\ell)}_m$$ is the $$m$$-th component of $$\mathbf{x}^{(\ell)}$$).

[^sphericaltensor]: The term "spherical tensor" comes from physics, where it refers to a set of quantities that transform under rotations according to a Wigner-D matrix of a specific degree. In the equivariant neural network literature, these are also called "steerable features" (because we can predict, or "steer," exactly how they change under any rotation) or simply "type-$$\ell$$ features."

[^physicsh]: From a physics standpoint, spherical harmonics are the eigenstates of angular momentum operators acting on the function space of the sphere. Angular momentum operators describe infinitesimal rotations, which is why the transformation of spherical harmonics under finite rotations is so well-behaved.

[^norm]: With an orthogonal $$\mathbf{C}$$, the two outputs are $$\mathbf{x} \cdot \mathbf{y} / \sqrt{3}$$ and $$\mathbf{x} \times \mathbf{y} / \sqrt{2}$$. Each block is fixed only up to a sign, and libraries also differ in how they normalize the blocks. Because a learned weight multiplies every block, these choices do not change what the network can express.
