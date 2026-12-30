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
<em>Note: This post is based on material I previously studied with <a href="https://seongsukim-ml.github.io/">Seongsu Kim</a>. For readers who want to go deeper, I highly recommend <a href="https://arxiv.org/abs/2512.13927">Sophia Tang's tutorial</a>, <a href="https://uvagedl.github.io/">Erik Bekkers' lecture series</a>, and <a href="https://arxiv.org/abs/2312.07511">Duval et al.'s Hitchhiker's Guide</a>. All three give comprehensive treatments with beautiful figures.</em>
</p>

## Introduction

Turn a molecule in your hand and nothing about its physics changes. Its energy stays the same, and the forces on its atoms turn along with it. A neural network does not know this. To a plain network, a turned molecule is just a new list of coordinates.

We can say what is missing in one equation. Let $$\mathbf{x}$$ be the positions of the atoms, $$R$$ a rotation, and $$\phi$$ a model that predicts a force on every atom.

> **Equivariance.** The model $$\phi$$ is equivariant under rotation if
>
> $$\phi(R\,\mathbf{x}) = R\,\phi(\mathbf{x}) \quad \text{for every rotation } R$$
>
> On the left, we turn the molecule and then predict. On the right, we predict and then turn the forces. If the output is a single number such as an energy, turning it does nothing, and we call $$\phi$$ invariant: $$\phi(R\,\mathbf{x}) = \phi(\mathbf{x})$$.
{: .block-definition }

The animation below compares the two sides. Two small models learn the forces in a toy molecule held together by springs. Both see it only in its upright position, which is our $$\mathbf{x}$$. Then we turn it by a growing angle and ask both models for the forces $$\phi(R\,\mathbf{x})$$ on the turned molecule.

{% include animation.liquid path="assets/img/blog/eq_forces.webp" still="assets/img/blog/eq_forces-still.webp" alt="Top: a small upright molecule labeled x with its forces, and an arrow labeled turn by R. Middle: the turned molecule R x in two panels. On the left, the teal arrows turn with the molecule. On the right, the red arrows grow and point in wrong directions. Bottom: the force error stays near zero for the left model and rises to about 360 percent for the right one." caption="Top: the upright molecule \(\mathbf{x}\) with its forces. Middle: the turned molecule \(R\,\mathbf{x}\) with the forces \(\phi(R\,\mathbf{x})\) from each model. The equivariant layer is the kind built in this post, and its arrows are the upright ones turned by \(R\). The plain network has two hidden layers. Its arrows should match the gray ones, which are the true forces. It reads a turned molecule as a badly distorted one, and after a large turn it pulls the atoms back toward where they used to be. Bottom: the size of the mismatch for each angle." %}

The model on the left never saw a turned molecule either. It gets the answer right because its layer cannot do anything else: whatever weights we train, the two sides of the equation agree.

Equivariance does not make a model accurate by itself. It removes a symmetry that the model would otherwise have to learn from data. This post builds the layer behind Tensor Field Networks, NequIP, MACE, and eSCN from the ground up, and asks one question along the way: which operations can a layer use without breaking the rule above?

The figures all work in the same way. The equation is at the top, and each object is labeled with its symbol. When an object turns, we have applied $$R$$ to it, and the question is what this does to the numbers that describe it. Two figures are exceptions, and they say so.

### The layer we are building

Each atom $$i$$ has a position $$\mathbf{r}_i$$ and a feature $$\mathbf{h}_i$$. Its neighbors are $$\mathcal{N}(i)$$, and the edge to a neighbor $$j$$ is the displacement $$\mathbf{r}_{ij} = \mathbf{r}_j - \mathbf{r}_i$$. A graph neural network computes a message on each edge, sums the messages at each atom, and updates the feature:

$$
\mathbf{m}_{ij} = \phi(\mathbf{h}_j, \mathbf{r}_{ij}), \qquad
\mathbf{m}_i = \sum_{j \in \mathcal{N}(i)} \mathbf{m}_{ij}, \qquad
\mathbf{h}'_i = \psi(\mathbf{h}_i, \mathbf{m}_i)
$$

The sum already respects rotation, since rotating every message rotates their sum. The work is in $$\phi$$ and $$\psi$$. If either one is an ordinary MLP acting on the components of a direction, the output no longer rotates with the molecule. The diagram shows which parts of the layer make up each of the three equations:

{% include figure.liquid loading="eager" path="assets/img/blog/eq_layer.svg" alt="Diagram of one layer. Brackets mark three equations. The neighbor feature, the direction encoded by spherical harmonics, and a function of the distance enter a product that forms the message. Messages are summed over neighbors. The sum enters an update with a linear map and a gate." class="img-fluid rounded" zoomable=true caption="One spherical equivariant layer, with the three equations above the boxes that compute them. In the message, the neighbor's feature \(\mathbf{h}_j\) meets the geometry of the edge \(\mathbf{r}_{ij}\) in a product \(\otimes_{\mathrm{cg}}\). The direction of the edge enters through spherical harmonics \(Y^{(\ell_f)}\), and its length through a learned function \(W\). The rest of the post explains each box." %}

## How Features Rotate

### Rotations and representations

The set of all rotations in 3D is called $$SO(3)$$. We can write each one as a $$3 \times 3$$ orthogonal matrix $$R$$ with determinant $$+1$$. Two rotations in a row make another rotation, every rotation can be undone, and one of them does nothing. A set of transformations with these properties is a group.[^group] Reflections and translations can be added, but we leave them aside here.[^translation]

A rotation acts on different quantities in different ways. An energy does not change. A force $$\mathbf{v}$$ becomes $$R\mathbf{v}$$. We will soon meet features with five or seven components, and we need to know what a rotation does to those as well. The answer is always a matrix that depends on the rotation:

> **Representation.** A representation of a group assigns to each element $$g$$ an invertible matrix $$D(g)$$ such that
>
> $$D(g_1 g_2) = D(g_1)\,D(g_2)$$
>
> The vector space on which the matrices act is called the carrier space.[^carrier]
{: .block-definition }

The condition says that rotating twice is the same as rotating once by the combined rotation. Energies use the trivial representation $$D(R) = 1$$, and forces use $$D(R) = R$$. A feature in an equivariant network is a list of numbers together with the representation that tells us how it rotates.

### A warm-up on the circle

What other representations are there? The circle, where a rotation is a single angle $$\alpha$$, already shows the pattern. Take the wave $$\cos(m\phi)$$ and turn it by $$\alpha$$. The turned wave at $$\phi$$ has the value that the original had at $$\phi - \alpha$$:

$$\cos\bigl(m(\phi - \alpha)\bigr) = \cos(m\alpha)\,\cos(m\phi) + \sin(m\alpha)\,\sin(m\phi)$$

The result is a mix of $$\cos(m\phi)$$ and $$\sin(m\phi)$$ with the same $$m$$. No other frequency appears. If we describe a pattern $$a\cos(m\phi) + b\sin(m\phi)$$ by its two coefficients, then turning the pattern multiplies them by a matrix:

$$\begin{bmatrix} a \\ b \end{bmatrix} \mapsto \begin{bmatrix} \cos m\alpha & -\sin m\alpha \\ \sin m\alpha & \cos m\alpha \end{bmatrix} \begin{bmatrix} a \\ b \end{bmatrix}$$

The plain wave $$\cos(m\phi)$$ has $$a = 1$$ and $$b = 0$$, so after the turn it has $$a = \cos m\alpha$$ and $$b = \sin m\alpha$$.

The figure draws this equation, one row for each $$m$$. On the left is the wave turned by $$\alpha$$. It equals the sum of the two waves next to it. These two never turn. They only grow, shrink, and change sign as $$a$$ and $$b$$ change. On the right, the same two numbers are drawn as an arrow, with $$a$$ along the horizontal axis and $$b$$ along the vertical axis. The matrix above turns this arrow by $$m\alpha$$.

From here on, colors in the figures have one meaning: purple is positive, amber is negative, and a stronger color is a larger value.

{% include animation.liquid loading="lazy" path="assets/img/blog/eq_circle.webp" still="assets/img/blog/eq_circle-still.webp" alt="Three rows for m equal to one, two, and three. Each row shows a wave turned by alpha, an equals sign, a cosine wave scaled by a, a plus sign, and a sine wave scaled by b, with the values of a and b below. At the end of each row, a and b form an arrow that turns by m times alpha." caption="Turning a wave by \(\alpha\). Each wave is drawn as a radius that depends on the angle \(\phi\). In every row, the turned wave on the left equals \(a\) times the cosine wave plus \(b\) times the sine wave. When the wave turns once, its coefficient arrow \((a, b)\) turns \(m\) times." %}

For $$m = 0$$ the wave is constant, and turning it changes nothing. Each $$m$$ thus gives its own representation: one number that stays fixed for $$m = 0$$, and a pair that turns $$m$$ times as fast for $$m \geq 1$$. Any reasonable function on the circle is a sum of these waves. This is its Fourier series. The coefficients of the whole function therefore split into small groups that rotate separately.

### The building blocks

This splitting is what we want to keep track of. A representation is **irreducible** if no nonzero proper subspace of its carrier space is mapped to itself by every rotation. For rotations, any finite-dimensional continuous representation that is not irreducible can be split: there is a change of basis $$P$$, the same for all rotations, with

$$P\,D(R)\,P^{-1} = \begin{bmatrix} D_1(R) & 0 \\ 0 & D_2(R) \end{bmatrix} \quad \text{for all } R$$

and we can keep splitting the blocks until each one is irreducible. The new matrix is a direct sum, written $$D_1 \oplus D_2$$: each block acts on its own components and ignores the others. The irreducible representations, or irreps for short, are the building blocks of every feature that rotates.

For 3D rotations, there is one irrep for each degree $$\ell = 0, 1, 2, \ldots$$, and it has dimension $$2\ell + 1$$. Its matrix is the **Wigner-D matrix** $$D^{(\ell)}(R)$$, of size $$(2\ell+1) \times (2\ell+1)$$. We number its rows and columns by the order $$m = -\ell, \ldots, \ell$$. The first two are familiar: $$D^{(0)}(R) = 1$$ describes scalars, and $$D^{(1)}(R)$$ is the rotation matrix $$R$$ itself, up to the ordering of the coordinates. From $$\ell = 2$$ on, we need a new picture.

## Spherical Harmonics

### Waves on the sphere

On the circle, the building blocks appeared as waves. The same works on the sphere, and the waves there are called spherical harmonics. The real spherical harmonic $$Y_\ell^m$$ takes a direction $$\hat{\mathbf{r}}$$, a unit vector, and returns a number.[^realsh] There are $$2\ell + 1$$ of them for each degree $$\ell$$, and together they form an orthonormal basis for the square-integrable functions on the sphere.

To draw such a function, start at the center and walk in the direction $$\hat{\mathbf{r}}$$ until the distance is $$\lvert Y_\ell^m(\hat{\mathbf{r}}) \rvert$$. Doing this for all directions gives a surface, and its color shows the sign of the function. This is the first of the two exceptions: the shapes turn only so that we can see them from all sides. The axes turn with them, and no function changes.

{% include animation.liquid loading="lazy" path="assets/img/blog/eq_harmonics.webp" still="assets/img/blog/eq_harmonics-still.webp" alt="A pyramid of sixteen three-dimensional shapes with purple and amber lobes, slowly turning together with a set of axes. One sphere for degree zero, three two-lobed shapes for degree one, five shapes for degree two, and seven for degree three, each with its formula. A small panel shows a direction sweeping over a two-lobed shape, with the distance to the surface marked." caption="Every real spherical harmonic up to degree three. Below each shape is its formula in the coordinates \((x, y, z)\) of the direction \(\hat{\mathbf{r}}\), up to a positive factor. A higher degree has more lobes, so it resolves finer differences in direction." %}

The first two rows are again familiar. $$Y_0^0$$ is a constant. The three functions of degree one are the coordinates of the direction, up to a common factor: $$Y_1^{-1} \propto y$$, $$Y_1^0 \propto z$$, and $$Y_1^1 \propto x$$. The usual ordering by $$m$$ thus lists a vector as $$(y, z, x)$$, which is worth remembering when reading library code.

Degree two describes a stretch. To see it, start from a sphere and let its radius vary with direction:

$$\rho(\hat{\mathbf{r}}) = 1 + \sum_{m=-2}^{2} f_m^{(2)}\, Y_2^m(\hat{\mathbf{r}})$$

The figure keeps one term of the sum at a time. This is the second exception. Nothing turns, and the only thing that changes in each panel is the number $$f_m^{(2)}$$:

{% include animation.liquid loading="lazy" path="assets/img/blog/eq_stretch.webp" still="assets/img/blog/eq_stretch-still.webp" alt="Five spheres in a row, each stretching and flattening along a different axis as the coefficient above it swings between positive and negative values." caption="The five ways to stretch a sphere. Each panel draws \(\rho(\hat{\mathbf{r}})\) as the distance from the center, for the coefficient written above it. The label below names the direction that is stretched when the coefficient is positive. With small coefficients the shapes are close to ellipsoids, but not exactly ellipsoids." %}

A positive $$f_0^{(2)}$$ gives an elongated shape along $$z$$, and a negative one gives a flattened shape. The coefficient $$f_2^{(2)}$$ stretches along $$x$$ and squeezes along $$y$$. Any stretch in any tilted direction is a mix of these five. This is why physical quantities such as stress and polarizability involve degree two. Each is a symmetric $$3 \times 3$$ matrix with six independent numbers: one overall size of degree zero, and five numbers of degree two that describe the stretch.

### How they rotate

On the circle, turning a wave mixed it only with waves of the same frequency. On the sphere, turning a spherical harmonic mixes it only with those of the same degree:

> **Rotation rule.** Write $$Y^{(\ell)}(\hat{\mathbf{r}}) = \bigl(Y_\ell^{-\ell}(\hat{\mathbf{r}}), \ldots, Y_\ell^{\ell}(\hat{\mathbf{r}})\bigr)^\top$$ for the vector of all spherical harmonics of degree $$\ell$$. For every rotation $$R$$,
>
> $$Y^{(\ell)}(R\,\hat{\mathbf{r}}) = D^{(\ell)}(R)\; Y^{(\ell)}(\hat{\mathbf{r}})$$
{: .block-lemma }

The reason is short. The functions of degree $$\ell$$ are the homogeneous polynomials of degree $$\ell$$ in $$x, y, z$$ whose Laplacian is zero, restricted to the sphere.[^physicsh] Rotating the coordinates changes neither the degree of a polynomial nor its Laplacian. So each component of $$Y^{(\ell)}(R\hat{\mathbf{r}})$$ is again a combination of the $$2\ell + 1$$ functions of degree $$\ell$$, which means that there is some matrix $$M(R)$$ with $$Y^{(\ell)}(R\hat{\mathbf{r}}) = M(R)\,Y^{(\ell)}(\hat{\mathbf{r}})$$. Applying this twice gives

$$M(R_1 R_2)\,Y^{(\ell)}(\hat{\mathbf{r}}) = Y^{(\ell)}(R_1 R_2\,\hat{\mathbf{r}}) = M(R_1)\,Y^{(\ell)}(R_2\,\hat{\mathbf{r}}) = M(R_1)M(R_2)\,Y^{(\ell)}(\hat{\mathbf{r}})$$

The $$2\ell+1$$ functions are linearly independent, so $$M(R_1R_2) = M(R_1)M(R_2)$$ and $$M$$ is a representation. It is the irrep of degree $$\ell$$, and we take it as our definition of $$D^{(\ell)}$$. Because the spherical harmonics are orthonormal and rotations preserve integrals over the sphere, $$D^{(\ell)}(R)$$ is an orthogonal matrix: $$D^{(\ell)}(R)^{-1} = D^{(\ell)}(R)^\top$$.

The rule above moves the point $$\hat{\mathbf{r}}$$. We can also turn the pattern and keep the point, as we did on the circle. A pattern $$f(\hat{\mathbf{r}}) = \mathbf{c}^\top Y^{(\ell)}(\hat{\mathbf{r}})$$ turned by $$R$$ has the value $$f(R^{-1}\hat{\mathbf{r}})$$ at $$\hat{\mathbf{r}}$$, and

$$f(R^{-1}\hat{\mathbf{r}}) = \mathbf{c}^\top D^{(\ell)}(R)^\top\, Y^{(\ell)}(\hat{\mathbf{r}}) = \bigl(D^{(\ell)}(R)\,\mathbf{c}\bigr)^\top Y^{(\ell)}(\hat{\mathbf{r}})$$

The transpose comes from $$R^{-1}$$, and it moves the matrix onto the coefficients. In both views, the vector with $$2\ell+1$$ components is multiplied by the same $$D^{(\ell)}(R)$$.

So a turned harmonic is a sum of the harmonics of its degree. Let us check this for $$Y_2^0$$, the stretch along $$z$$. By itself it uses only $$m = 0$$, so its five coefficients are $$\mathbf{e}_0 = (0, 0, 1, 0, 0)^\top$$. The rule says that the turned shape has the coefficients $$\mathbf{c} = D^{(2)}(R)\,\mathbf{e}_0$$, which is the middle column of the matrix:

$$Y_2^0(R^{-1}\hat{\mathbf{r}}) = \sum_{m=-2}^{2} c_m\, Y_2^m(\hat{\mathbf{r}}), \qquad \mathbf{c} = D^{(2)}(R)\,\mathbf{e}_0$$

The animation goes through these two equations from top to bottom. The matrix turns $$\mathbf{e}_0$$ into five numbers. Each number multiplies one of the five basic stretches, and we add them to a sphere one after another. After the fifth, the sum on the left is the turned shape on the right. Then $$R$$ keeps changing. The matrix and the five numbers change with it, and the two sides stay equal.

{% include animation.liquid loading="lazy" path="assets/img/blog/eq_mix.webp" still="assets/img/blog/eq_mix-still.webp" alt="Top: an upright stretched sphere, and a five by five matrix whose middle column is outlined, multiplied by a vector with a single nonzero entry, which gives five numbers. Middle: five slightly stretched spheres joined by plus signs, each with one of these numbers. Bottom: a plain sphere that changes shape as the five terms are added, until it equals the tilted shape on the right. Then the shape turns while the matrix and the numbers change." caption="A turned \(Y_2^0\) as a sum of the five harmonics of degree two. Top: \(D^{(2)}(R)\) times \(\mathbf{e}_0\) picks the outlined column, and this gives the five coefficients \(c_m\). Middle: each term \(c_m Y_2^m\), drawn as a change of a sphere. Bottom left: the terms added up. Bottom right: \(Y_2^0\) turned by \(R\), with its long axis along the dark rod. The squares of the five coefficients always add up to one, because \(D^{(2)}(R)\) is orthogonal." %}

### Spherical tensors

We can now say what the features in an equivariant network are.

> **Spherical tensor.** A spherical tensor of degree $$\ell$$ is a vector $$\mathbf{f}^{(\ell)} \in \mathbb{R}^{2\ell+1}$$ that transforms under a rotation $$R$$ as
>
> $$\mathbf{f}^{(\ell)} \mapsto D^{(\ell)}(R)\,\mathbf{f}^{(\ell)}$$
{: .block-definition }

Such features are also called steerable features or type-$$\ell$$ features.[^sphericaltensor] The vector $$Y^{(\ell)}(\hat{\mathbf{r}}_{ij})$$ is one example, and it is how the direction of an edge enters the network.

A node usually carries several degrees at once, stacked into a direct sum

$$\mathbf{h} = \mathbf{h}^{(0)} \oplus \mathbf{h}^{(1)} \oplus \cdots \oplus \mathbf{h}^{(L)}$$

where $$L$$ is the maximum degree. Each degree also has several channels. With 64 channels, $$\mathbf{h}^{(1)}$$ holds 64 separate vectors, and a rotation turns every one of them in the same way.

## Mixing Degrees with Clebsch-Gordan Products

### What a linear layer can do

The first operation to try is a linear layer. Suppose a matrix $$A$$ maps features of degree $$\ell_1$$ to features of degree $$\ell_2$$. Equivariance requires $$A\,D^{(\ell_1)}(R) = D^{(\ell_2)}(R)\,A$$ for every rotation. By Schur's lemma, only two cases are possible: if $$\ell_1 \neq \ell_2$$ then $$A = 0$$, and if $$\ell_1 = \ell_2$$ then $$A$$ is a multiple of the identity.

An equivariant linear layer can therefore mix the channels within each degree, but it cannot move information from one degree to another. It cannot turn a direction into a scalar, for example. For that we need to multiply two features.

### Multiplying two vectors

Take two vectors $$\mathbf{x}$$ and $$\mathbf{y}$$. We can reach the tip of $$\mathbf{x}$$ by walking along axis 1, then axis 2, then axis 3. The three steps are its coordinates $$x_1, x_2, x_3$$, and $$\mathbf{y}$$ has three steps of its own. Multiplying every step of $$\mathbf{x}$$ with every step of $$\mathbf{y}$$ gives nine products, which fill a multiplication table:

{% include animation.liquid loading="lazy" path="assets/img/blog/eq_table.webp" still="assets/img/blog/eq_table-still.webp" alt="Two dark arrows in a frame of three numbered axes, each with a colored path of three steps leading to its tip. Between them, a three by three table is filled cell by cell while the matching step of each arrow is highlighted. Then the arrows turn and every number changes." caption="From two arrows to nine products. The colored path to the tip of each arrow shows its steps along axes 1, 2, and 3. The same three numbers are listed on the left of the table for \(\mathbf{x}\) and on top for \(\mathbf{y}\). The cell in row \(a\) and column \(b\) is \(x_a y_b\). Then we turn both arrows by the same \(R\). The axes stay, so the steps change, and with them all nine products." %}

What do these products mean? To see it, lay the two arrows flat in the plane of axes 1 and 2, so that the table has only four cells. Each cell is a rectangle, with a step of $$\mathbf{x}$$ as one side and a step of $$\mathbf{y}$$ as the other:

{% include animation.liquid loading="lazy" path="assets/img/blog/eq_area.webp" still="assets/img/blog/eq_area-still.webp" alt="Left: two dark arrows in a plane with two numbered axes. Right: a two by two table whose cells are rectangles, filled one by one. The rectangle of the cell in row 1, column 2 moves into the plane, and the rectangle of the mirrored cell is cut away from it. What remains leans over until it is the parallelogram with the two arrows as sides. Then the arrows turn. The four rectangles change, but the area of the parallelogram stays the same." caption="Each product is the area of a rectangle. Take the rectangle \(x_1 y_2\) and remove the area of the mirrored one, \(x_2 y_1\). What is left has the same area as the parallelogram with the two arrows as sides. When the arrows turn, all four cells change, but this area does not." %}

The cells form two meaningful combinations:

- **The diagonal tells how well the arrows line up.** Its cells multiply steps along the same axis. Their sum $$x_1 y_1 + x_2 y_2$$ is the dot product. It is zero when the arrows are at right angles. If $$\mathbf{x}$$ is a force and $$\mathbf{y}$$ is a displacement, it is the work done by the force.
- **Mirrored cells tell how far the arrows open up.** They multiply steps at right angles to each other. Their difference $$x_1 y_2 - x_2 y_1$$ is the area between the arrows, with a minus sign if $$\mathbf{y}$$ is clockwise from $$\mathbf{x}$$. It is zero when the arrows are parallel. If $$\mathbf{x}$$ is a lever arm and $$\mathbf{y}$$ is a force, it is the torque.

Neither number changes when the arrows turn together in the plane. The two combinations that are left, $$x_1 y_1 - x_2 y_2$$ and $$x_1 y_2 + x_2 y_1$$, do change. They turn twice as fast as the arrows, just like the pattern $$m = 2$$ on the circle.

In three dimensions, there are three mirrored pairs, one for each pair of axes. Each pair gives the area between the arrows as seen along the remaining axis. These three areas are the steps of the cross product $$\mathbf{x} \times \mathbf{y}$$.

The full table of nine products is the matrix $$\mathbf{x}\mathbf{y}^\top$$. Turning both arrows replaces $$\mathbf{x}$$ by $$R\mathbf{x}$$ and $$\mathbf{y}$$ by $$R\mathbf{y}$$, so the table becomes $$R\,\mathbf{x}\mathbf{y}^\top R^\top$$. To see what this does, we split the table with the same combinations as before:

$$
\begin{aligned}
\mathbf{x}\mathbf{y}^\top ={}& \underbrace{\tfrac{1}{3}(\mathbf{x} \cdot \mathbf{y})\,I}_{\text{degree 0}} + \underbrace{\tfrac{1}{2}\bigl(\mathbf{x}\mathbf{y}^\top - \mathbf{y}\mathbf{x}^\top\bigr)}_{\text{degree 1}} \\
&+ \underbrace{\tfrac{1}{2}\bigl(\mathbf{x}\mathbf{y}^\top + \mathbf{y}\mathbf{x}^\top\bigr) - \tfrac{1}{3}(\mathbf{x} \cdot \mathbf{y})\,I}_{\text{degree 2, called } S}
\end{aligned}
$$

Each of the three tables describes an object that we can draw in the same axes.

- **Degree 0 is a ball.** The table holds one number, the average of the diagonal. The diagonal adds up to the dot product $$\mathbf{x} \cdot \mathbf{y}$$, so this number never changes when the vectors turn. Its representation is $$D^{(0)}(R) = 1$$.
- **Degree 1 is an arrow.** The table compares each cell with its mirror image across the diagonal. Only three of its cells are independent. The cells (2,3), (3,1), and (1,2) are the steps of the arrow $$\frac{1}{2}\,\mathbf{x} \times \mathbf{y}$$ along axes 1, 2, and 3. This arrow is perpendicular to both vectors, and its length is the area of the triangle between them. It turns by the same $$R$$ as the vectors, which is $$D^{(1)}(R)$$ up to the ordering of the coordinates.
- **Degree 2 is a stretch.** What is left is symmetric, and its diagonal adds up to zero, so it has five independent numbers. It deforms a ball: in the direction of a unit vector $$\hat{\mathbf{n}}$$, the surface moves in proportion to $$\hat{\mathbf{n}}^\top S\,\hat{\mathbf{n}}$$, where $$S$$ is this table. Along axis 1, this is simply the cell (1,1). When the vectors turn, $$S$$ becomes $$R S R^\top$$. This turns the stretch, and it multiplies its five numbers by $$D^{(2)}(R)$$.

Together, the three tables account for all $$1 + 3 + 5 = 9$$ numbers. In the figure, each table sits below its term in the equation and above the object that it describes:

{% include animation.liquid loading="lazy" path="assets/img/blog/eq_pieces.webp" still="assets/img/blog/eq_pieces-still.webp" alt="Top: the equation. Below it, a three by three table of numbers equal to the sum of three other tables, which appear one by one. Bottom: the object for each table, drawn in the same three numbered axes: two arrows, a ball, one arrow with a colored path to its tip, and a stretched ball. Then everything turns, and only the degree 0 table and its ball stay the same." caption="The table \(\mathbf{x}\mathbf{y}^\top\) as a sum of three tables. The outlined cells can be read off the object below. For the ball and the stretch, they are the colors where axes 1, 2, and 3 come out of the surface: purple where it is pushed out and amber where it is pulled in. For the arrow, they are the three steps to its tip. Then \(\mathbf{x}\) and \(\mathbf{y}\) turn by \(R\), and the bottom line says what happens to each part." %}

This is the whole idea of the Clebsch-Gordan product: multiply everything with everything, then split the result into parts that rotate separately.

### The general rule

Now take spherical tensors $$\mathbf{x}$$ of degree $$\ell_1$$ and $$\mathbf{y}$$ of degree $$\ell_2$$. All their products form the matrix $$\mathbf{x}\mathbf{y}^\top$$, which rotates as

$$\mathbf{x}\mathbf{y}^\top \mapsto D^{(\ell_1)}(R)\;\mathbf{x}\mathbf{y}^\top\;D^{(\ell_2)}(R)^\top$$

To treat the products as one feature vector, list the entries of this matrix row by row and call the result $$\mathbf{x} \otimes \mathbf{y}$$. It has $$(2\ell_1+1)(2\ell_2+1)$$ components, and the rule becomes[^kron]

$$\mathbf{x} \otimes \mathbf{y} \mapsto \bigl(D^{(\ell_1)}(R) \otimes D^{(\ell_2)}(R)\bigr)\,(\mathbf{x} \otimes \mathbf{y})$$

where $$\otimes$$ between matrices is the Kronecker product. This is a valid representation, but it is not irreducible, so a change of basis can split it, just as we split the table above. For products, the answer is known exactly: there is an orthogonal matrix $$C$$, the same for all rotations, with

$$C\,\bigl(D^{(\ell_1)}(R) \otimes D^{(\ell_2)}(R)\bigr)\,C^\top = D^{(\lvert \ell_1 - \ell_2 \rvert)}(R) \oplus \cdots \oplus D^{(\ell_1 + \ell_2)}(R)$$

Each degree from $$\lvert \ell_1 - \ell_2 \rvert$$ to $$\ell_1 + \ell_2$$ appears exactly once. For two vectors this gives degrees 0, 1, and 2, with dimensions $$1 + 3 + 5 = 9$$. The figure shows this for the arrows $$\mathbf{x}$$ and $$\mathbf{y}$$ from before. On each side, a matrix that depends on $$R$$ multiplies the nine products and gives the nine products of the turned arrows:

{% include animation.liquid loading="lazy" path="assets/img/blog/eq_blocks.webp" still="assets/img/blog/eq_blocks-still.webp" alt="Left: a full nine by nine grid of changing purple and amber cells times a column of nine cells equals another column. Right: a grid with nonzero cells only inside three diagonal blocks of size one, three, and five, times a column split into the same groups. The first cell of the column stays the same during the turn." caption="What a rotation \(R\) does to the nine products. Left: in the original order, any entry of the matrix can be nonzero, so every product mixes with every other. Right: after the change of basis \(C\), the same rotation has three blocks, one for each degree. Each block acts only on its own part of the column. The degree 0 product never changes. The entries inside the blocks change with \(R\), but the zeros outside never do." %}

The sorted products $$C\,(\mathbf{x} \otimes \mathbf{y})$$ are what we wanted: one spherical tensor for each output degree. The entries of $$C$$ are the Clebsch-Gordan coefficients.

> **Clebsch-Gordan (CG) tensor product.** The part of degree $$\ell$$ of the product of $$\mathbf{x}^{(\ell_1)}$$ and $$\mathbf{y}^{(\ell_2)}$$ is
>
> $$\bigl(\mathbf{x}^{(\ell_1)} \otimes_{\text{cg}} \mathbf{y}^{(\ell_2)}\bigr)^{(\ell)}_m = \sum_{m_1=-\ell_1}^{\ell_1} \sum_{m_2=-\ell_2}^{\ell_2} C^{(\ell, m)}_{(\ell_1, m_1),(\ell_2, m_2)}\; x^{(\ell_1)}_{m_1}\, y^{(\ell_2)}_{m_2}$$
>
> for each $$\ell$$ from $$\lvert \ell_1 - \ell_2 \rvert$$ to $$\ell_1 + \ell_2$$. It transforms by $$D^{(\ell)}(R)$$.
{: .block-definition }

The coefficients are fixed numbers, computed once and never trained. For two vectors, they give $$\mathbf{x} \cdot \mathbf{y} / \sqrt{3}$$ for degree 0, $$\mathbf{x} \times \mathbf{y} / \sqrt{2}$$ for degree 1, and the stretch above for degree 2, written in an orthonormal basis.[^norm]

### Which degrees can talk

In a message, one of the two factors is the neighbor's feature and the other is the direction of the edge, $$Y^{(\ell_f)}(\hat{\mathbf{r}}_{ij})$$. The degree $$\ell_f$$ of this filter decides which degrees can exchange information.

{% include figure.liquid loading="eager" path="assets/img/blog/eq_wiring.svg" alt="Three wiring diagrams between input degrees zero to three on the left and output degrees zero to three on the right. With filter degree zero the lines are horizontal. With filter degrees one and two, each input connects to a wider range of outputs." class="img-fluid rounded" zoomable=true caption="Each line is an allowed product. It goes from the input degree \(\ell_{\text{in}}\) on the left to an output degree \(\ell\) on the right that satisfies the rule at the top, with degree 0 in the first row and degree 3 in the last. Dark lines are the paths into degree 1. (a) A filter of degree 0 carries no direction, and each degree stays where it is. (b) A filter of degree 1 connects neighboring degrees. A scalar can only become a vector. (c) A filter of degree 2 reaches further." %}

Atoms start with scalars only. Edge directions give them vectors and higher degrees in the first layer, and later layers can bring that information back down to a scalar.

## The Complete Layer

### The message

We can now fill in the message. For each output degree $$\ell$$, we take every allowed pair of input degree and filter degree and add the results:

> **Equivariant message.** With distance $$r_{ij} = \lVert \mathbf{r}_{ij} \rVert$$ and direction $$\hat{\mathbf{r}}_{ij} = \mathbf{r}_{ij} / r_{ij}$$,
>
> $$\mathbf{m}_{ij}^{(\ell)} = \sum_{\ell_{\text{in}},\, \ell_f} W^{(\ell_{\text{in}}, \ell_f, \ell)}(r_{ij}) \; \bigl( \mathbf{h}_j^{(\ell_{\text{in}})} \otimes_{\text{cg}} Y^{(\ell_f)}(\hat{\mathbf{r}}_{ij}) \bigr)^{(\ell)}$$
>
> The sum runs over pairs with $$\lvert \ell_{\text{in}} - \ell_f \rvert \leq \ell \leq \ell_{\text{in}} + \ell_f$$. Each $$W(r_{ij})$$ is a learned function of the distance, usually a small MLP. With several channels, it is a matrix that mixes the channels.
{: .block-definition }

Check the rotation rule term by term. Under a rotation, $$W(r_{ij})$$ does not change because distances do not. The feature and the filter are each multiplied by their own Wigner-D matrix, and the CG product turns this into a single $$D^{(\ell)}(R)$$ in front. This matrix is the same for every term and every neighbor, so it also comes out of the sums. No condition on the weights was needed, so training can never break the rule.

The first layer is easy to picture. If every neighbor starts with the same scalar and we ignore the distances, atom $$i$$ receives one vector for each degree:

$$\mathbf{m}_i^{(\ell)} = \sum_{j \in \mathcal{N}(i)} Y^{(\ell)}(\hat{\mathbf{r}}_{ij})$$

We can use these numbers as the coefficients of a pattern on the sphere around the atom, $$\sum_{\ell} \mathbf{m}_i^{(\ell)} \cdot Y^{(\ell)}(\hat{\mathbf{r}})$$. The pattern shows what the atom knows about its neighbors. In the figure, the bars are the numbers $$\mathbf{m}_i^{(\ell)}$$, and the shape above them is the pattern that they describe. We turn the neighbors by $$R$$. Each group of bars is then multiplied by its own $$D^{(\ell)}(R)$$, and so the pattern turns by $$R$$ as well:

{% include animation.liquid loading="lazy" path="assets/img/blog/eq_neighbors.webp" still="assets/img/blog/eq_neighbors-still.webp" alt="Three panels with the same three teal neighbors turning around a center. With degrees up to one the central shape is a rounded blob. With degrees up to two it is elongated. With degrees up to four it has one clear lobe pointing at each neighbor. Below each shape, bars show the four, nine, or twenty-five numbers that describe it." caption="What atom \(i\), at the center, receives from its neighbors \(j = 1, 2, 3\) (teal) in the first layer. The distance from the center is the size of the pattern in that direction, scaled separately in each panel, and amber marks negative values. With degrees up to 1, the atom knows only the average direction. With degrees up to 4, it can tell the three neighbors apart." %}

This is why networks carry higher degrees. A larger $$L$$ gives a sharper view of the directions around each atom. In the opening animation, the left model is this first layer cut down to its simplest form: scalars in, one vector out, with a separate $$W$$ for each pair of atoms.

### The nonlinearity

Messages are nonlinear in the positions, but they are linear in the features $$\mathbf{h}_j$$, since the filter $$Y^{(\ell_f)}(\hat{\mathbf{r}}_{ij})$$ does not depend on them. Stacking such layers without a nonlinearity would keep the whole network linear in its initial atom features. We need a nonlinearity, and applying one to each component does not work. ReLU sets negative components to zero, but which components are negative depends on how the molecule is oriented.

Scalars are the exception. They do not change under rotation, so any function can be applied to them. For higher degrees, we can let a scalar decide how much of the feature passes through. This is the **gate**:

$$\mathbf{h}^{(\ell)} \leftarrow \sigma(s)\,\mathbf{h}^{(\ell)}$$

Here $$s$$ is a scalar feature produced by the layer, one for each channel, and $$\sigma$$ is an activation such as the sigmoid. Multiplying by a scalar commutes with $$D^{(\ell)}(R)$$, so the gate is equivariant. A simpler version uses the length of the feature itself, $$s = \lVert \mathbf{h}^{(\ell)} \rVert$$, which is invariant because $$D^{(\ell)}(R)$$ is orthogonal. Another choice is to multiply features with each other through a CG product, which is nonlinear in the features. MACE builds on this.

### The output

An update combines the old feature with the summed messages through linear layers and a gate. After $$T$$ layers, we read out the answer from the degree that matches it. For the energy, each atom's scalars are mapped to one number, and the numbers are summed over the atoms.

Forces can be read directly from the features of degree 1. They can also be computed as the gradient $$\mathbf{F}_i = -\nabla_{\mathbf{r}_i} E$$ of the predicted energy. The gradient of an invariant energy is automatically equivariant, and the resulting forces are guaranteed to conserve energy, which matters for molecular dynamics. The price is a backward pass through the network for each evaluation.

## Making It Fast

CG products are expensive. There are about $$L^3$$ allowed combinations of input, filter, and output degree, and each has a block of coefficients with about $$L^3$$ entries. A direct implementation therefore costs $$O(L^6)$$ per edge and channel.

The eSCN model (<span id="cite-passaro2023"></span>[Passaro & Zitnick, 2023](#ref-passaro2023)) uses equivariance itself to avoid most of this work. We are free to rotate everything, compute the message, and rotate back. So for each edge, choose the rotation $$R$$ that places the edge on the $$z$$ axis. On that axis, every spherical harmonic with $$m \neq 0$$ is zero. The figure applies $$R$$ step by step and shows all the numbers $$Y_\ell^m(R\,\hat{\mathbf{r}}_{ij})$$ that the filter would use:

{% include animation.liquid loading="lazy" path="assets/img/blog/eq_align.webp" still="assets/img/blog/eq_align-still.webp" alt="Left: an arrow from atom i to atom j turns until it lies on the vertical z axis. Right: sixteen bars for the harmonics of degrees zero to three. As the arrow reaches the axis, all bars shrink to zero except the middle bar of each degree." caption="Turning the edge from atom \(i\) to atom \(j\) onto the \(z\) axis. Each bar is one number \(Y_\ell^m(R\,\hat{\mathbf{r}}_{ij})\). When the edge lies on the axis, only the bar with \(m = 0\) survives in each degree." %}

With a single nonzero filter component per degree, most of the sum disappears. An output of order $$m$$ now depends only on inputs of order $$m$$ and $$-m$$. For each order, what remains is a learned linear map from input degrees to output degrees, which costs $$O(L^2)$$. With $$O(L)$$ orders, the total is $$O(L^3)$$. Rotating the features into the edge frame and back also costs $$O(L^3)$$, because each $$D^{(\ell)}(R)$$ acts on its own degree.

## From This Layer to Modern Architectures

Well-known models change one part of this layer at a time. Tensor Field Networks (<span id="cite-thomas2018"></span>[Thomas et al., 2018](#ref-thomas2018)) introduced the recipe that we followed: spherical tensors, spherical harmonic filters, learned radial functions, and CG products. NequIP (<span id="cite-batzner2022"></span>[Batzner et al., 2022](#ref-batzner2022)) used it for interatomic potentials, with forces from the energy gradient, and showed that equivariance greatly reduces the amount of training data needed.

Later models work on two limits of the basic layer. One is that each message involves only a pair of atoms. MACE (<span id="cite-batatia2022"></span>[Batatia et al., 2022](#ref-batatia2022)) multiplies the summed messages with themselves, so that one layer already describes several neighbors at once. Equiformer (<span id="cite-liao2023"></span>[Liao & Smidt, 2023](#ref-liao2023)) instead weights the messages with attention computed from scalars. The other limit is cost, which eSCN addresses with the edge-aligned trick above.

In all of them, the test for a new operation is the one we started with: rotate the input, and see whether the output rotates with it.

For broader treatments, see Tang's guide to spherical equivariant transformers (<span id="cite-tang2025"></span>[Tang, 2025](#ref-tang2025)), Bekkers' lectures (<span id="cite-bekkers2024"></span>[Bekkers, 2024](#ref-bekkers2024)), and the survey of geometric GNNs by Duval et al. (<span id="cite-duval2023"></span>[Duval et al., 2023](#ref-duval2023)).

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

[^group]: The formal definition also asks that composition be associative, $$(R_1R_2)R_3 = R_1(R_2R_3)$$, which matrix multiplication satisfies.

[^translation]: Translations are handled by using only relative positions $$\mathbf{r}_{ij}$$, which do not change when the whole molecule is shifted. Reflections need one more label. A force flips in a mirror, but the cross product of two forces does not, even though both have degree one. Networks that respect reflections, such as NequIP, store this parity alongside the degree.

[^carrier]: Different authors use "carrier space," "representation space," or simply "the space $$V$$." I use "carrier space" to emphasize that this is the space whose elements get transformed by the representation matrices.

[^realsh]: Physics texts usually use complex spherical harmonics. The real ones are fixed linear combinations of them. Most equivariant network libraries use real spherical harmonics, which avoid complex arithmetic. The matrices $$D^{(\ell)}(R)$$ in this post are the real versions, too.

[^sphericaltensor]: The term "spherical tensor" comes from physics. "Steerable" refers to the fact that we can predict, or steer, exactly how the feature changes under any rotation.

[^physicsh]: For example, $$xy$$ and $$x^2 - y^2$$ have degree two and zero Laplacian. The polynomial $$x^2 + y^2 + z^2$$ does not qualify, and on the sphere it is just the constant 1, which already belongs to degree zero. In physics, the same functions appear as eigenstates of angular momentum, which generates rotations.

[^kron]: This is the identity $$A\,\mathbf{x}\,(B\,\mathbf{y})^\top = A\,(\mathbf{x}\mathbf{y}^\top)\,B^\top$$, written for a vector. If we stacked the columns of $$\mathbf{x}\mathbf{y}^\top$$ instead of its rows, the two Kronecker factors would swap places.

[^norm]: Each block of $$C$$ is fixed only up to a sign, and libraries also differ in how they normalize the blocks. Because a learned weight multiplies every block, these choices do not change what the network can express.
