---
layout: post
title: "Spherical Equivariant Layers for 3D Atomic Systems"
date: 2026-02-02
last_updated: 2026-12-31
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

Suppose we are given the atom types and the 3D coordinates of a molecule, and we would like to predict its energy and the force acting on each atom. If we rotate the molecule, how should the predictions change? The energy should remain the same, whereas each force should rotate by the same amount as the molecule.

One way to incorporate this prior knowledge into a neural network is to augment the training data by randomly rotating the molecules and the corresponding forces. However, even if we fit the augmented training data perfectly, there is no guarantee that the model will behave as expected for an arbitrary rotation. Can we design a neural network that satisfies this property by construction?

In this post, I will explain how *spherical equivariant layers* address this problem. We will start from a standard graph neural network (GNN) and discuss how we can use irreducible representations, spherical harmonics, and Clebsch-Gordan tensor products to construct the layers used in models such as Tensor Field Networks, MACE, and eSCN.

### High-Level Architecture

Each atom $$i$$ is associated with a position $$\mathbf{r}_i$$ and a node feature $$\mathbf{h}_i$$. Its neighboring atoms are denoted by $$\mathcal{N}(i)$$, and the edge from atom $$j$$ to atom $$i$$ is described by the relative displacement

$$\mathbf{r}_{ij} = \mathbf{r}_j - \mathbf{r}_i.$$

In other words, although the message travels from $$j$$ to $$i$$, we describe the neighbor as seen from atom $$i$$, so $$\mathbf{r}_{ij}$$ points from $$i$$ to $$j$$.

For simplicity, consider the following message passing layer of a GNN.

$$
\begin{aligned}
\mathbf{m}_{ij} &= \phi(\mathbf{h}_j, \mathbf{r}_{ij}), \\
\mathbf{m}_i &= \sum_{j \in \mathcal{N}(i)} \mathbf{m}_{ij}, \\
\mathbf{h}'_i &= \psi(\mathbf{h}_i, \mathbf{m}_i).
\end{aligned}
$$

Each neighbor $$j$$ sends a message $$\mathbf{m}_{ij}$$ to atom $$i$$. Atom $$i$$ sums the incoming messages to obtain $$\mathbf{m}_i$$ and then updates its feature using $$\psi$$.

**A spherical equivariant layer uses the same message passing procedure.** We keep the same neighbors and the same sum. What changes is how we parameterize the two learnable functions that compute the messages and update the atom features.

{% include figure.liquid loading="eager" path="assets/img/blog/eq_message_passing.svg" alt="Three neighbors send messages to atom i, which adds them and updates its feature. The standard and spherical GNN rows have identical arrows and neighbor sums. The spherical GNN uses rotation-equivariant functions for the edge message and the atom update." class="img-fluid rounded" zoomable=true caption="One round of message passing. Both rows use the same neighbor sum (teal). In the spherical GNN, the message function \(\phi_{\mathrm{eq}}\) and the subsequent node update \(\psi_{\mathrm{eq}}\) (purple) respect rotations." %}

Why can we keep the sum? Suppose each neighbor sends a 3D vector. If rotating the molecule by $$R$$ rotates every message by $$R$$, the sum automatically rotates in the same way.

$$\sum_{j\in\mathcal{N}(i)} R\,\mathbf{m}_{ij} = R\sum_{j\in\mathcal{N}(i)} \mathbf{m}_{ij}$$

The sum is also independent of the order in which we list the neighbors. The question is how to make the message function $$\phi$$ produce vectors that rotate this way in the first place. The same question applies to the node update $$\psi$$ and the final readout.

A standard choice of $$\phi$$ does not have this property. For example, suppose we use a multilayer perceptron (MLP) to map a 3D vector to another 3D vector. In general, rotating the input and applying the MLP gives a different result from applying the MLP and rotating the output. We would like the two results to coincide for any rotation. This motivates the following definition.

> **Equivariance.** A function $$\phi$$ is equivariant with respect to a symmetry, such as rotation, if transforming the input and then applying $$\phi$$ gives the same result as applying $$\phi$$ first and then transforming the output. For example, if we rotate a molecule $$\mathbf{x}$$ by a rotation $$R$$ and then predict forces, we should obtain the same result as predicting forces first and then rotating them:
>
> $$\note{gray}{\phi(R\,\mathbf{x})}{rotate, then predict} = \note{gray}{R\,\phi(\mathbf{x})}{predict, then rotate} \quad \text{for every rotation } R$$
>
> If the output is a single number such as an energy, rotating it does nothing, and we call $$\phi$$ invariant: $$\phi(R\,\mathbf{x}) = \phi(\mathbf{x})$$. We will state this for general features once we have introduced representations.
{: .block-definition }

As an example, consider two models trained to predict the forces acting on the atoms of a toy molecule connected by springs. Both models were trained on 6,000 small random distortions of the molecule, all of them in the same upright orientation. In the following figure, we take one distorted molecule $$\mathbf{x}$$, gradually rotate it, and compare the predictions $$\phi(R\,\mathbf{x})$$ of the two models with the ground truth.

{% include animation.liquid path="assets/img/blog/eq_forces.webp" still="assets/img/blog/eq_forces-still.webp" alt="Top: a small upright molecule labeled x with its forces, and an arrow labeled turn by R. Middle: the turned molecule R x in two panels. On the left, the teal arrows turn with the molecule. On the right, the red arrows grow and point in wrong directions. Bottom: the force error stays near zero for the left model and rises to about 360 percent for the right one." caption="Top: the upright molecule \(\mathbf{x}\) with its forces. Middle: the turned molecule \(R\,\mathbf{x}\) with the forces \(\phi(R\,\mathbf{x})\) from each model. The equivariant layer is the kind built in this post, and its arrows are the upright ones turned by \(R\). The plain network has two hidden layers. Its arrows should match the gray ones, which are the true forces. It reads a turned molecule as a badly distorted one, and after a large turn it pulls the atoms back toward where they used to be. Bottom: the difference between the predicted and the true forces, relative to the size of the true forces, for each angle. Equivariance makes this curve flat. It is also close to zero because the layer predicts the upright forces well." %}

Note that the equivariant model has never seen the rotated configurations during training either. Once it correctly predicts the forces for $$\mathbf{x}$$, the predictions for *all* the rotated configurations are determined by equivariance. Of course, if the prediction for the original configuration is inaccurate, rotating the molecule will simply rotate the error as well.

In the following figures, I use the same notation as in the equations so that we can see how each quantity changes when we apply a rotation $$R$$. I will explicitly mention the two cases where the animation illustrates a different operation.

## Mathematical Foundations

### Groups and Symmetries

So far, we have considered a single rotation $$R$$. Now suppose we rotate a molecule by $$R_2$$ and then by $$R_1$$. We should obtain the same result whether we transform a feature twice or apply the transformation corresponding to $$R_1R_2$$ once. To formalize this requirement, let us first introduce the notion of a group.

First, note that the composition of two rotations is again a rotation, and the composition is associative. We also have the identity rotation and an inverse for each rotation. These four properties define a *group*. In particular, the group of rotations in three dimensions is called the special orthogonal group $$SO(3)$$, consisting of $$3 \times 3$$ orthogonal matrices with determinant $$+1$$. In this post, we focus on rotations and leave translations and reflections aside.[^translation]

A group only tells us how rotations combine with each other. We also need to describe what a rotation does to an object, such as the position of an atom. This is the role of a *group action*, which describes how a group transforms the elements of some space $$X$$. For each group element $$g \in G$$ and each point $$x \in X$$, the action produces a transformed point $$g \cdot x \in X$$.

Coming back to our requirement, transforming an object twice should be the same as transforming it once by the composition. The action must therefore satisfy two properties: the identity element does nothing ($$e \cdot x = x$$), and composing group elements before acting is the same as acting sequentially ($$(g_1 \cdot g_2) \cdot x = g_1 \cdot (g_2 \cdot x)$$). For example, $$SO(3)$$ acts on 3D space by rotating vectors: $$R \cdot \mathbf{v} = R\mathbf{v}$$.

Let us check the second property on a molecule $$\mathbf{x}$$, where a rotation acts on the position of every atom.

$$\note{gray}{R_1\cdot(R_2\cdot\mathbf{x})}{two turns} = \note{gray}{(R_1R_2)\cdot\mathbf{x}}{one turn}$$

{% include animation.liquid loading="lazy" path="assets/img/blog/eq_compose.webp" still="assets/img/blog/eq_compose-still.webp" alt="Top row: a molecule x is turned by R two, which is 50 degrees, and the result is turned by R one, which is 80 degrees. Bottom row: the same molecule is turned once by the composed rotation R one R two, which is 130 degrees. The two molecules at the right end have the same orientation." caption="Rotating a molecule twice or once. Top: we first apply \(R_2\) and then \(R_1\). Bottom: we apply the composed rotation \(R_1R_2\). The arcs show how far atom 1 has turned in each step." %}

In the top row, the molecule turns by $$50^\circ$$ and then by $$80^\circ$$. In the bottom row, it turns once by $$130^\circ$$. Atoms 1 and 2 end up in the same place, which is the requirement we started with. Note that $$R_1R_2$$ applies $$R_2$$ first. The order makes no difference in the plane, as in this figure, but in three dimensions it generally does.

So far, the rotations acted on positions. The features of a neural network are also vectors, so we are mainly interested in actions that multiply a vector by a matrix. These are called representations.

### Group Representations

Once the symmetry is fixed, the next question is how different features transform under it. A scalar such as energy does not change when the molecule rotates. A vector such as force rotates with the molecule. Higher-order quantities such as quadrupole moments transform in more complex ways. *Group representations* formalize these transformation laws, letting us categorize features by their response to rotation.

> **Group representation.** A representation of a group $$G$$ assigns to each group element $$g$$ an invertible matrix $$D(g)$$ acting on a vector space $$V$$, such that the matrices respect the group structure: $$D(g_1 \cdot g_2) = D(g_1) D(g_2)$$.
>
> Here, $$V$$ is called the *carrier space*.[^carrier] In the context of neural networks, we can think of $$V$$ as the space of possible feature vectors and $$D(g)$$ as the matrix specifying how to transform a feature in $$V$$.
{: .block-definition }

For example, consider the force acting on an atom. The carrier space is $$\mathbb{R}^3$$, and for a rotation $$R \in SO(3)$$, the representation matrix is the $$3 \times 3$$ rotation matrix itself, i.e., $$D(R)=R$$. Hence, a force $$\mathbf{v}$$ transforms as $$R\mathbf{v}$$. This is called the *standard representation* of $$SO(3)$$.

For the energy of the molecule, the carrier space is $$\mathbb{R}$$ and we simply set $$D(R)=1$$ for every rotation $$R$$. This is called the *trivial representation*. Note that both choices satisfy the composition rule in the above definition.

We can now state equivariance for general features. Suppose that the input of a layer transforms by $$D_{\text{in}}(R)$$ and its output by $$D_{\text{out}}(R)$$. The layer is equivariant if

$$\phi\bigl(D_{\text{in}}(R)\,\mathbf{x}\bigr) = D_{\text{out}}(R)\,\phi(\mathbf{x}) \quad \text{for every rotation } R.$$

Predicting a force corresponds to $$D_{\text{out}}(R)=R$$, and predicting an energy corresponds to $$D_{\text{out}}(R)=1$$. To design such layers, we need to know which representations a feature can have.

If we predict both the energy $$E$$ and the force $$\mathbf{v}$$ on one atom, we can concatenate them into a four-dimensional feature. Its transformation law is

$$\begin{bmatrix} E \\ \mathbf{v} \end{bmatrix} \;\mapsto\; \begin{bmatrix} 1 & 0 \\ 0 & R \end{bmatrix} \begin{bmatrix} E \\ \mathbf{v} \end{bmatrix}$$

The following figure shows this matrix for a molecule with a force $$\mathbf{v}$$ on its dark atom. We look at the molecule from above and turn it in the plane of the page, so $$R$$ is a rotation around the third axis, which points toward us.

{% include animation.liquid loading="lazy" path="assets/img/blog/eq_represent.webp" still="assets/img/blog/eq_represent-still.webp" alt="Left: a molecule with a force arrow on its dark atom turns in the plane, and colored bars show the two components of the arrow along the fixed axes 1 and 2. Right: a four by four matrix times the upright feature gives the turned feature. The matrix has a one by one block equal to one for the energy and a three by three rotation block for the force. The energy does not change while the force components do." caption="One rotation acting on the energy and the force. Left: the force \(\mathbf{v}\) turns with the molecule, and the bars show its components along the fixed axes 1 and 2. Right: the matrix \(D(R)\) multiplies the feature of the upright molecule and gives the feature of the turned one. The two outlined blocks are \(1\) for the energy and \(R\) for the force. Purple is positive and amber is negative. The numbers are made up for illustration." %}

The column on the right lists the energy and the three components of the force after the rotation. The entries $$v_1$$ and $$v_2$$ are what the two bars on the left show. After a quarter turn, for example, the force $$(0.80, 0.35, 0.40)$$ has become $$(-0.35, 0.80, 0.40)$$. The energy stays at $$-0.60$$ throughout, since its block of the matrix is always $$1$$. The entries outside the two blocks are always zero, so the energy never mixes with the force.

Here, we knew how to split the four numbers into a scalar and a vector because we chose the two quantities ourselves. How would we find such a split for features computed from the geometry of a molecule?

### Circular Harmonics

To answer this question, let us look at how features computed from a direction respond to a rotation. We start with a single neighbor $$j$$ of atom $$i$$. For simplicity, let us stay in the plane, where a rotation is given by one angle. If the neighbor is at the angle $$\phi$$, measured counterclockwise from the horizontal axis, its direction is $$(x,y)=(\cos\phi,\sin\phi)$$. Rotating the molecule by $$\alpha$$ changes the angle to $$\phi+\alpha$$, and the addition formulas give

$$\note{gray}{\begin{bmatrix} \cos(\phi+\alpha) \\ \sin(\phi+\alpha) \end{bmatrix}}{rotated direction} = \note{purple}{\begin{bmatrix} \cos\alpha & -\sin\alpha \\ \sin\alpha & \cos\alpha \end{bmatrix}}{representation} \note{gray}{\begin{bmatrix} \cos\phi \\ \sin\phi \end{bmatrix}}{direction}.$$

Hence, the direction transforms by a representation of the group of planar rotations $$SO(2)$$, namely the $$2\times 2$$ rotation matrix. This is the planar version of the force example.

Now let us compute a different feature from the same arrow. If we drop a vertical line from its tip to the horizontal axis, we obtain a right triangle with legs $$x$$ and $$y$$. Its signed area is $$\frac{1}{2}xy=\frac{1}{2}\cos\phi\sin\phi$$, which is negative when $$x$$ and $$y$$ have opposite signs. How does the area change when we rotate the molecule?

The double-angle formula tells us that the area is $$\frac{1}{4}\sin(2\phi)$$. After the rotation, it becomes

$$\tfrac{1}{4}\sin\bigl(2(\phi+\alpha)\bigr) = \tfrac{1}{4}\bigl(\cos(2\alpha)\,\sin(2\phi) + \sin(2\alpha)\,\cos(2\phi)\bigr).$$

The right-hand side contains $$\cos(2\phi)$$, which we cannot compute from the area alone. For example, the area is zero at both $$\phi=0^\circ$$ and $$\phi=90^\circ$$. If we turn each arrow by $$45^\circ$$, the first area becomes $$1/4$$ and the second becomes $$-1/4$$. To predict what a rotation does to $$\sin(2\phi)$$, we also need to keep $$\cos(2\phi)$$. The two together transform as

$$\begin{bmatrix} \cos(2(\phi+\alpha)) \\ \sin(2(\phi+\alpha)) \end{bmatrix} = \note{purple}{\begin{bmatrix} \cos 2\alpha & -\sin 2\alpha \\ \sin 2\alpha & \cos 2\alpha \end{bmatrix}}{a new representation} \begin{bmatrix} \cos(2\phi) \\ \sin(2\phi) \end{bmatrix}.$$

This is the same law as for the direction, except that the angle of the matrix is $$2\alpha$$. The following figure shows the direction, the area, and the new pair while the neighbor moves once around atom $$i$$.

{% include animation.liquid loading="lazy" path="assets/img/blog/eq_triangle.webp" still="assets/img/blog/eq_triangle-still.webp" alt="Left: an arrow from atom i to neighbor j turns counterclockwise, with a shaded right triangle between the arrow and the horizontal axis. Middle: the signed area of the triangle against the angle, a wave with two periods in one turn. Right: the pair cosine two phi and sine two phi drawn as an arrow, which makes two turns while the neighbor makes one. Its height follows the area." caption="How does the area under an arrow change when the arrow turns? Left: the direction to neighbor \(j\) and the triangle it forms with the horizontal axis (purple for positive area, amber for negative). Middle: the area at each angle \(\phi\). Right: the pair \((\cos 2\phi,\sin 2\phi)\) drawn as an arrow. Its height, the colored bar, is four times the area." %}

The curve in the middle goes through two full periods while the neighbor goes around once. For example, the area is $$1/4$$ at $$\phi=45^\circ$$ and again at $$\phi=225^\circ$$, where the arrow on the left points the opposite way and $$x$$ and $$y$$ are both negative. The arrow on the right makes two full turns. Its height is $$\sin(2\phi)$$, i.e., four times the area. The area is thus one component of a vector that turns twice as fast as the molecule.

There is nothing special about the factor of two. For every integer $$m\geq 1$$, the pair $$(\cos(m\phi),\sin(m\phi))$$ transforms as

$$\begin{bmatrix} \cos(m(\phi+\alpha)) \\ \sin(m(\phi+\alpha)) \end{bmatrix} = \begin{bmatrix} \cos m\alpha & -\sin m\alpha \\ \sin m\alpha & \cos m\alpha \end{bmatrix} \begin{bmatrix} \cos(m\phi) \\ \sin(m\phi) \end{bmatrix},$$

so each frequency $$m$$ gives a representation of $$SO(2)$$. The direction is the case $$m=1$$, and the area belongs to $$m=2$$. For $$m=0$$, the cosine is the constant one and we obtain the trivial representation. These functions are called the **circular harmonics**. They are the real and imaginary parts of $$e^{im\phi}$$, and you may recognize them as the Fourier basis on the unit circle $$S^1$$.

So far, $$\phi$$ was the angle of one neighbor. Since the circular harmonics form a basis, we can also use them to describe an arbitrary function on the circle, with $$\phi$$ standing for any direction around the atom. What happens when we rotate such a function? Suppose we turn the wave $$\cos(m\phi)$$ by $$\alpha$$. The value we see in the direction $$\phi$$ is the one that used to be at $$\phi-\alpha$$, and the addition formula gives

$$\cos\bigl(m(\phi - \alpha)\bigr) = \cos(m\alpha)\,\cos(m\phi) + \sin(m\alpha)\,\sin(m\phi).$$

The rotated wave is a combination of the two original waves with the same frequency, and no other frequency appears. If we start with $$a\cos(m\phi)+b\sin(m\phi)$$, the coefficients transform as

$$\begin{bmatrix} a \\ b \end{bmatrix} \mapsto \begin{bmatrix} \cos m\alpha & -\sin m\alpha \\ \sin m\alpha & \cos m\alpha \end{bmatrix} \begin{bmatrix} a \\ b \end{bmatrix},$$

which is the same matrix as before. To see this in a figure, we first need a way to draw a wave around the circle.

How do we draw a function $$f(\phi)$$ on the circle? Starting at the center, look to the right and turn counterclockwise by $$\phi$$. In that direction, draw a line of length $$r = \lvert f(\phi)\rvert$$. Color it purple if $$f(\phi)$$ is positive and amber if it is negative. Where $$f(\phi)=0$$, the curve passes through the center. Repeating this for all directions gives the colored lobes in the following figure.

{% include animation.liquid loading="lazy" path="assets/img/blog/eq_circle.webp" still="assets/img/blog/eq_circle-still.webp" alt="At 120 degrees counterclockwise from the right, the cosine wave reaches halfway to the unit circle in amber, giving minus one half. For m equal to 1, 2, and 3, the rotated wave is the sum of the scaled cosine and sine waves. The coefficient arrow turns m times as fast." caption="Turning a wave by \(\alpha\). The angle \(\phi\) selects a direction. The radius gives the magnitude of the wave in that direction, and the color gives its sign (purple for positive, amber for negative). As the wave on the left turns by \(\alpha\), the coefficient vector \((a,b)\) on the right turns by \(m\alpha\)." %}

The top of the figure shows how to read one value. Take $$f(\phi)=\cos\phi$$. At $$\phi=120^\circ$$, we have $$\cos(120^\circ)=-1/2$$. The amber lobe therefore extends halfway from the center to the unit circle in that direction.

The rows below turn a wave by $$\alpha$$, each with a different frequency $$m$$. The two middle columns show the cosine and sine waves scaled by $$a=\cos(m\alpha)$$ and $$b=\sin(m\alpha)$$, respectively. Adding their signed values at the same $$\phi$$ gives the value of the rotated wave on the left.

### Irreducible Representations

Let us return to our question of how to split a feature. The area used one product of the two coordinates. Suppose we compute all three products $$x^2$$, $$xy$$, and $$y^2$$ from the direction to a neighbor. What happens to these three numbers when we rotate the molecule? For example, rotating by $$\alpha$$ takes $$x^2$$ to

$$(x\cos\alpha-y\sin\alpha)^2 = x^2\cos^2\alpha - 2xy\sin\alpha\cos\alpha + y^2\sin^2\alpha.$$

Even the first entry depends on all three products. However, we already know combinations that behave in a simpler way. The sum $$x^2+y^2=1$$ does not change at all, and the circular harmonics for $$m=2$$ are $$\cos(2\phi)=x^2-y^2$$ and $$\sin(2\phi)=2xy$$. This gives us a change of basis that separates the three products into two groups that transform independently.

$$
\underbrace{\begin{bmatrix} 1&0&1 \\ 1&0&-1 \\ 0&2&0 \end{bmatrix}}_{P}
\begin{bmatrix}x^2\\xy\\y^2\end{bmatrix}
=
\begin{bmatrix}1\\\cos(2\phi)\\\sin(2\phi)\end{bmatrix}
$$

The matrix $$P$$ is invertible, so we have kept all the information in the three products. The same $$P$$ works for every rotation angle.

Could we split the last two entries further? Over the real numbers, this would require a line in the two-dimensional feature space that every rotation preserves. But turning the molecule by $$45^\circ$$ turns this pair by $$90^\circ$$, taking any line to a perpendicular one. Thus, the two entries must stay together.

> **Irreducible representation.** A representation is *irreducible* if the only subspaces preserved by every group element are the zero subspace and the entire carrier space.[^irreps]
{: .block-definition }

For the rotation groups we consider, we can split a reducible representation into independent blocks. If $$D(g)$$ describes how the original coordinates transform, then a single invertible matrix $$P$$ makes all the matrices block diagonal in the new coordinates.

$$P\,D(g)\,P^{-1} = \begin{bmatrix} D_1(g) & 0 \\ 0 & D_2(g) \end{bmatrix} \qquad \text{for every } g\in G$$

We call this a **direct sum** and write it as $$D_1\oplus D_2$$. For the three products above, the first block is $$1$$ and the second is the rotation matrix for twice the angle. Both blocks are irreducible.

The same idea applies in three dimensions. In our energy and force example, the two blocks were already visible. Energy is a scalar, and the force is a 3D vector. The scalar representation is irreducible because it is one-dimensional. The vector representation is also irreducible because the rotations of any nonzero vector span all of $$\mathbb{R}^3$$.

Every finite-dimensional continuous representation of $$SO(3)$$ decomposes into a direct sum of irreducible representations (irreps). What other irreps can we obtain from the direction between two atoms?

---

## Spherical Harmonics and Spherical Tensors

### Spherical Harmonics

Let us repeat the same steps in three dimensions. Write the relative displacement as its length times a unit direction $$\hat{\mathbf{r}}=(x,y,z)$$. We now have six quadratic products $$x^2,y^2,z^2,xy,yz,xz$$. As on the circle, one combination is constant, namely $$x^2+y^2+z^2=1$$. What happens to the other five?

They are the three cross terms $$xy,yz,xz$$ and two combinations of squares, $$3z^2-1$$ and $$x^2-y^2$$. These five functions transform together under 3D rotations, just as $$\cos(2\phi)$$ and $$\sin(2\phi)$$ did under planar rotations. They are examples of **spherical harmonics**, the analogue of circular harmonics on the unit sphere $$S^2$$.

The real spherical harmonics $$Y_\ell^m$$ form a complete orthonormal basis for square-integrable real functions on $$S^2$$.[^realsh] Each $$Y_\ell^m: S^2 \to \mathbb{R}$$ takes a direction and returns a real number. They are indexed by degree $$\ell \geq 0$$ and order $$-\ell \leq m \leq \ell$$, so for each degree $$\ell$$ there are $$2\ell + 1$$ spherical harmonics.

The order $$m$$ is the frequency we saw on the circle. If we walk once around the $$z$$-axis and denote the angle around it by $$\varphi$$, then $$Y_\ell^m$$ changes as $$\cos(m\varphi)$$ for $$m \geq 0$$ and as $$\sin(\lvert m\rvert\varphi)$$ for $$m < 0$$. For example, $$x^2-y^2$$ and $$xy$$ are proportional to $$\cos 2\varphi$$ and $$\sin 2\varphi$$, corresponding to $$m = 2$$ and $$m = -2$$. Hence, a rotation around the $$z$$-axis by $$\alpha$$ only mixes the orders $$m$$ and $$-m$$, using the same $$2\times 2$$ matrix with angle $$m\alpha$$ as before. This will later allow us to compute messages efficiently. A rotation around any other axis mixes all $$2\ell+1$$ orders of a degree.

We can draw a spherical harmonic in much the same way as we drew a wave on the circle. For each unit direction $$\hat{\mathbf{r}}=(x,y,z)$$, we draw a radius proportional to $$\lvert Y_\ell^m(\hat{\mathbf{r}})\rvert$$. Again, purple means positive and amber means negative. We scale each shape so that its longest radius has the same length. The following figure shows all spherical harmonics up to degree three, one row for each degree.

{% include animation.liquid loading="lazy" path="assets/img/blog/eq_harmonics.webp" still="assets/img/blog/eq_harmonics-still.webp" alt="Sixteen real spherical harmonics grouped by degree and order. Two views of the x harmonic track its positive tip as it turns with the x-axis about the vertical z-axis. The overhead view measures the angle from a dashed starting line." caption="Every real spherical harmonic up to degree three. The two insets follow the same point on the \(x\) harmonic. At left we look down the \(z\)-axis and measure the turn from the dashed line. At right we see the same turn from the viewpoint used for the table. Each formula is given up to a positive factor and uses \(x^2+y^2+z^2=1\). A higher degree has more lobes, so it resolves finer differences in direction." %}

What is rotating in this figure? Imagine putting each shape on a turntable with the $$x$$- and $$y$$-axes drawn on it. As the turntable spins about the vertical $$z$$-axis, the shape and its axes turn together. This lets us see the same function from different sides.

For example, look at the shape labeled $$x$$ in the $$\ell=1$$ row. Its purple tip always points along the positive $$x$$-axis. After a quarter turn, the tip and the axis have both moved by $$90^\circ$$, so the formula in these coordinates is still $$x$$. The shape labeled $$z$$ looks the same throughout the turn because rotating about the $$z$$-axis leaves the height of every point unchanged.

The $$\ell=2$$ row contains the five functions from the beginning of this section. The three harmonics in the $$\ell=1$$ row are proportional to the Cartesian coordinates. In order of increasing $$m$$, we have $$Y_1^{-1}\propto y$$, $$Y_1^0\propto z$$, and $$Y_1^1\propto x$$. We refer to a feature that transforms like the degree-$$\ell$$ row as a *type-$$\ell$$ feature*. A type-1 feature therefore rotates like a 3D vector, with its components listed in the order $$(y,z,x)$$. This ordering is worth remembering when reading library code.

What do the five components of a type-2 feature represent? Let us start with a unit sphere and use a spherical harmonic to change its radius. In each direction $$\hat{\mathbf{r}}$$, we add a small positive multiple of the **signed** value of the harmonic to the radius. A positive value pushes the surface out and a negative value pulls it in.

Let us try one harmonic from each degree. Compare what happens at the two poles for $$\ell=1$$ and $$\ell=2$$.

| Degree $$\ell$$ | $$2\ell+1$$ | Effect on a unit sphere |
|:---:|:---:|:---|
| 0 | 1 | A constant expands the sphere uniformly. |
| 1 | 3 | $$z$$ pushes the north pole out and pulls the south pole in. |
| **2** | **5** | $$3z^2-1$$ pushes both poles out and pulls the equator in **(middle panel below)**. |
| 3 | 7 | $$xyz$$ pushes out four octants and pulls in the other four. |

{% include animation.liquid loading="lazy" path="assets/img/blog/eq_stretch.webp" still="assets/img/blog/eq_stretch-still.webp" alt="Five panels show the five degree-two harmonics deforming a sphere, one per panel. In the middle, the sphere stretches along the vertical axis for a positive coefficient and flattens for a negative one." caption="The five ways to stretch a sphere. The five panels correspond to the five degree-two harmonics, from \(m=-2\) to \(m=2\). The axes stay fixed. In the middle panel, a positive coefficient stretches the sphere along \(z\), and a negative one flattens it." %}

Each panel varies just one coefficient $$f_m^{(2)}$$, keeping the other four at zero. If we vary all five, the changes in radius add up in each direction.

$$\rho(\hat{\mathbf{r}}) = 1 + \sum_{m=-2}^{2} f_m^{(2)}\, Y_2^m(\hat{\mathbf{r}})$$

With all five coefficients set to zero, we recover the unit sphere. For small coefficients, the deformed surface looks like an ellipsoid, although the equation above does not generally describe an exact ellipsoid.

Why do five components suffice for a stretch in any direction? To tilt the middle panel toward a unit vector $$\mathbf{n}$$, we replace $$z$$ in $$3z^2-1$$ by $$\mathbf{n}\cdot\hat{\mathbf{r}}$$. Expanding the square gives three cross terms $$xy,yz,xz$$ and three squared terms $$x^2,y^2,z^2$$. Since $$x^2+y^2+z^2=1$$, we can absorb the constant $$-1$$ into the squared terms. Their coefficients then sum to $$3\lVert\mathbf{n}\rVert^2-3=0$$, leaving two independent combinations of the squared terms, $$3z^2-1$$ and $$x^2-y^2$$. Together with the three cross terms, this gives the five components in the figure.

We encounter the same count in the polarizability of a molecule. Its symmetric $$3\times 3$$ matrix has six independent entries. One number describes the response common to all directions (degree zero), and the other five describe how the response varies with direction (degree two).

### Wigner-D Matrices

On the circle, rotating a direction by $$\alpha$$ rotates the pair $$(\cos(m\phi),\sin(m\phi))$$ by $$m\alpha$$. What matrix plays the same role for the five functions in the degree-two row?

Let us collect the values in any one row into a vector

$$Y^{(\ell)}(\hat{\mathbf{r}}) = \bigl(Y_\ell^{-\ell}(\hat{\mathbf{r}}),\ldots,Y_\ell^\ell(\hat{\mathbf{r}})\bigr)^\top.$$

When we rotate the input direction by $$R$$, the entries in this vector mix only with one another. The $$(2\ell+1)\times(2\ell+1)$$ matrix that describes this mixing is called the **Wigner-D matrix** of degree $$\ell$$.

$$Y^{(\ell)}(R\,\hat{\mathbf{r}}) = D^{(\ell)}(R)\,Y^{(\ell)}(\hat{\mathbf{r}})$$

For $$\ell=0$$, we have $$D^{(0)}(R)=1$$. For $$\ell=1$$, we recover the usual rotation matrix up to the ordering of the coordinates. For $$\ell=2$$, we obtain a $$5\times5$$ matrix acting on the five components of a symmetric traceless tensor.

More generally, each row gives an irreducible representation of $$SO(3)$$. Up to a change of basis, these account for all its finite-dimensional continuous irreps, one for each nonnegative integer $$\ell$$. Writing the transformation one component at a time gives the following identity.[^indexing]

> **Spherical harmonic transformation.** If $$\hat{\mathbf{r}}$$ is a unit direction vector, evaluating a degree-$$\ell$$ spherical harmonic at the rotated direction $$R\hat{\mathbf{r}}$$ is equivalent to mixing the spherical harmonics at the original direction:
>
> $$Y_\ell^m(R\,\hat{\mathbf{r}}) = \sum_{m'=-\ell}^{\ell} D^{(\ell)}_{mm'}(R) \, Y_\ell^{m'}(\hat{\mathbf{r}})$$
>
> Rotating a spherical harmonic of degree $$\ell$$ produces a linear combination of *same-degree* harmonics. Spherical harmonics of different degrees never mix; they transform independently.[^physicsh]
{: .block-lemma }

Why do spherical harmonics of different degrees transform independently? Their formulas suggest an answer. For example, the five harmonics of degree 2 are quadratic polynomials in $$x, y, z$$. Rotating the coordinates turns a quadratic polynomial into another quadratic polynomial, so it cannot produce, e.g., a cubic one.

We saw that one combination of the six quadratic products, $$x^2+y^2+z^2$$, is constant on the sphere, so it belongs to degree 0. We can separate it from the other five using the Laplacian $$\Delta = \partial_x^2 + \partial_y^2 + \partial_z^2$$, the sum of the second derivatives along the three axes. It is nonzero for $$x^2+y^2+z^2$$ and zero for $$xy$$, $$x^2-y^2$$, and $$2z^2 - x^2 - y^2$$. The last one is our harmonic $$3z^2 - 1$$, since $$x^2 + y^2 = 1 - z^2$$ on the sphere.

In general, the degree-$$\ell$$ spherical harmonics are the polynomials whose terms all have degree $$\ell$$ and whose Laplacian is zero, restricted to the unit sphere. The Laplacian does not depend on the choice of axes, so a rotation preserves both properties. Hence, after rotation, we can still express the function as a linear combination of the same $$2\ell + 1$$ basis functions.

Applying the transformation first with $$R_2$$ and then with $$R_1$$ gives the representation property, which is the requirement we started from:

$$D^{(\ell)}(R_1R_2)=D^{(\ell)}(R_1)D^{(\ell)}(R_2)$$

The matrix is orthogonal because the real spherical harmonics are orthonormal and rotations preserve the inner product of functions on the sphere.

The features inside a network are usually not evaluations at a single direction. It is often more natural to think of them as the coefficients of a function on the sphere, as in the example of the circle, where we rotated a *function* and considered how its coefficients changed. Do the coefficients transform in the same way as the evaluations?

Consider a linear combination of degree-$$\ell$$ spherical harmonics with $$2\ell+1$$ coefficients $$\mathbf{c}$$. If we rotate this function by $$R$$, we obtain

$$\mathbf{c}^\top Y^{(\ell)}(R^{-1}\hat{\mathbf{r}}) = \mathbf{c}^\top D^{(\ell)}(R)^\top\, Y^{(\ell)}(\hat{\mathbf{r}}) = \bigl(D^{(\ell)}(R)\,\mathbf{c}\bigr)^\top Y^{(\ell)}(\hat{\mathbf{r}})$$

As in the case of the circle, we evaluate the original function at $$R^{-1}\hat{\mathbf{r}}$$ to compute the value of the rotated function at $$\hat{\mathbf{r}}$$. The first equality follows from the orthogonality of $$D^{(\ell)}(R)$$. Hence, both the vector of function evaluations and the vector of coefficients transform according to the same Wigner-D matrix.

Let us check this with an example. Suppose we rotate $$Y_2^0$$ by $$R$$ while keeping the coordinate axes fixed. How can we express this tilted shape using the five degree-two harmonics in the original coordinates?

As in the example on the circle, we can write the rotated function as a linear combination of the original basis functions.

$$Y_2^0(R^{-1}\hat{\mathbf{r}}) = \sum_{m=-2}^{2} c_m\, Y_2^m(\hat{\mathbf{r}})$$

Where do the five coefficients come from? Before the rotation, we only had $$Y_2^0$$. In the order $$m=-2,-1,0,1,2$$, its coefficient vector is the basis vector $$\mathbf{e}_0=(0,0,1,0,0)^\top$$. Applying the rotation $$R$$ to the shape amounts to applying the Wigner-D matrix to this vector.

$$\mathbf{c}=D^{(2)}(R)\,\mathbf{e}_0$$

The following figure shows both the sum and the coefficients.

{% include animation.liquid loading="lazy" path="assets/img/blog/eq_mix.webp" still="assets/img/blog/eq_mix-still.webp" alt="The tilted shape at upper left is reconstructed at upper right by adding the five weighted degree-two harmonics in the middle row. At the bottom, the five weights match the outlined middle column of the Wigner-D matrix, selected by the basis vector for the upright shape." caption="A rotated \(Y_2^0\) as a linear combination of the five degree-two harmonics. Compare the tilted shape on the left with the sum on the right. The numbers under the five terms are the entries of \(\mathbf{c}=D^{(2)}(R)\mathbf{e}_0\), shown below. As \(R\) varies, the weights change and the two shapes continue to match." %}

The rotated shape is at the upper left. The deformation that originally pointed along the $$z$$-axis now points along the dark rod. In the upper right, we start with a sphere and add the five terms in the middle row from left to right. In each direction, we add the changes in radius. Purple pushes the surface outward and amber pulls it inward. Once we have added all five terms, we recover the tilted shape on the left.

The bottom row computes the coefficients. Since the only nonzero entry of $$\mathbf{e}_0$$ is the middle one, the multiplication simply picks out the middle column of $$D^{(2)}(R)$$, which is outlined. Since the matrix is orthogonal, the five coefficients satisfy $$\sum_{m=-2}^2 c_m^2=1$$ for every rotation.

Going back to the message passing layer, evaluating the spherical harmonics at the direction from atom $$i$$ to atom $$j$$ gives us an edge feature with exactly the transformation property we wanted.

### Spherical Tensors

Recall that in our message passing layer, atom $$i$$ adds the messages it receives from its neighbors. For a simple example, suppose each neighbor $$j$$ sends the degree-one feature $$Y^{(1)}(\hat{\mathbf{r}}_{ij})$$. Up to a common scale and the ordering of the coordinates, this is just an arrow pointing from $$i$$ to $$j$$.

Suppose atom $$i$$ has two neighbors whose directions form a right angle. The sum of their arrows points halfway between them and is longer than either arrow by a factor of $$\sqrt{2}$$. We could never obtain this vector by evaluating $$Y^{(1)}$$ at a single unit direction, since all of those arrows have the same length.

How does the sum transform when we rotate the molecule? Let us fix $$\ell$$ and add the $$2\ell+1$$ components of the messages entry by entry. Rotating the molecule multiplies every message by the same matrix, so we can factor it out of the sum.

$$\sum_{j\in\mathcal{N}(i)} D^{(\ell)}(R)\,\mathbf{m}_{ij}^{(\ell)} = D^{(\ell)}(R)\sum_{j\in\mathcal{N}(i)} \mathbf{m}_{ij}^{(\ell)}$$

Thus, even when the sum no longer represents a single direction, it still obeys the same rotation law. This motivates the following definition.

> **Spherical tensor.** A spherical tensor[^sphericaltensor] of degree $$\ell$$ is a $$(2\ell+1)$$-dimensional vector $$\mathbf{f}^{(\ell)} \in \mathbb{R}^{2\ell+1}$$ that transforms under rotation $$R$$ according to the Wigner-D matrix:
>
> $$\mathbf{f}^{(\ell)} \mapsto D^{(\ell)}(R) \, \mathbf{f}^{(\ell)}$$
>
> The carrier space is $$\mathbb{R}^{2\ell+1}$$, the space of coefficients of the degree-$$\ell$$ spherical harmonics. The components are indexed by order $$m \in \{-\ell, \ldots, \ell\}$$, mirroring the spherical harmonic indices.
{: .block-definition }

In particular, $$Y^{(\ell)}(\hat{\mathbf{r}})$$ is an example of a spherical tensor of degree $$\ell$$ for any direction $$\hat{\mathbf{r}}$$. More generally, we can use any feature in the carrier space of the corresponding irrep of $$SO(3)$$, provided that it satisfies the above transformation rule. Neural network layers operating on these features equivariantly are called *spherical equivariant layers*.

We could also **concatenate** the two neighbors' arrows. This preserves rotation equivariance as well, since each three-component block rotates separately. But now we have six numbers, and swapping the neighbors swaps the two blocks. Adding the arrows gives us three numbers that are independent of the order in which we list the neighbors.

A single degree is rarely enough, as the energy and the force already have different types. In our layer, we **sum over neighbors** separately for each degree, then **concatenate the degrees** at each atom. This concatenation is the direct sum $$\oplus$$ we encountered earlier. Each block transforms according to its own Wigner-D matrix.

$$\mathbf{f} = \mathbf{f}^{(0)} \oplus \mathbf{f}^{(1)} \oplus \mathbf{f}^{(2)} \oplus \cdots \oplus \mathbf{f}^{(L)}$$

Here, $$L$$ denotes the maximum degree. For example, the concatenation of the energy and the force we considered earlier corresponds to $$\mathbf{f}^{(0)} \oplus \mathbf{f}^{(1)}$$.

In practice, we typically use multiple copies of the same representation, which we refer to as *channels*. For example, we may use 64 type-1 vectors at each node. In this case, we can represent the type-1 feature by a matrix of shape $$(3, 64)$$. Rotating the molecule amounts to multiplying each of the 64 columns by the same rotation matrix.

Which degrees do we need to include in the model? This partly depends on the prediction task. For example, to directly predict forces using a linear readout, we need type-1 features. Alternatively, we can predict the energy from type-0 features and compute the forces by differentiating the energy with respect to the atomic positions. As we will see below, even when the output is a scalar, increasing the maximum degree $$L$$ allows us to retain more information about the relative directions of neighboring atoms.

---

## Clebsch-Gordan Tensor Products

How can we combine two spherical tensors to obtain another spherical tensor? We have already seen that adding two spherical tensors of the same degree gives us a tensor of that degree. Can we obtain a tensor whose degree differs from both inputs?

For example, suppose we have two degree-one tensors, i.e., two 3D vectors $$\mathbf{x}$$ and $$\mathbf{y}$$. Their dot product tells us how well the vectors align. Rotating both vectors together leaves the dot product unchanged.

$$(R\mathbf{x})^\top(R\mathbf{y}) = \mathbf{x}^\top R^\top R\,\mathbf{y} = \mathbf{x}^\top\mathbf{y}$$

Thus, we have combined two degree-one tensors to obtain a degree-zero tensor.

Could an equivariant linear layer alone produce a scalar that depends on these two vectors? By Schur's lemma, a linear map $$A$$ between two irreps satisfying $$A\,D^{(\ell_1)}(R) = D^{(\ell_2)}(R)\,A$$ for every rotation is zero if $$\ell_1 \neq \ell_2$$ and a scalar multiple of the identity if $$\ell_1 = \ell_2$$. To see why, consider a linear map from a vector $$\mathbf{v}$$ to a scalar, i.e., $$\mathbf{a}^\top\mathbf{v}$$. If the output does not change when we rotate $$\mathbf{v}$$, the vector $$\mathbf{a}$$ cannot point in any particular direction, so it has to be zero. Similarly, a matrix that maps vectors to vectors cannot treat one direction differently from another, so it can only scale all of them equally. Hence, with multiple channels, an equivariant linear layer can mix the channels of a given type, but it cannot transfer information across different types.

The dot product is not restricted in this way because it multiplies the two features with each other. It multiplies corresponding components and adds the results. If we allow products of any pair of components, which output degrees can we obtain from two spherical tensors of degrees $$\ell_1$$ and $$\ell_2$$?

### The Idea

The idea is to first compute all pairwise products of the components of the two input features, i.e., their tensor product. For two 3D vectors, this gives us nine numbers. We know that summing three of these numbers gives us the dot product, which is invariant to rotations. What information do the remaining degrees of freedom represent?

Recall how we separated the three products $$x^2,xy,y^2$$ into a scalar and a pair that rotates by twice the angle. Can we find a similar change of basis for the nine products of two 3D vectors? The coefficients of the corresponding change of basis are called the *Clebsch-Gordan (CG) coefficients*.

### The Naive Tensor Product

To ask this question for arbitrary types, consider two spherical tensors $$\mathbf{x}^{(\ell_1)}$$ and $$\mathbf{y}^{(\ell_2)}$$ of types $$\ell_1$$ and $$\ell_2$$. Recall that a type-$$\ell$$ feature has $$2\ell + 1$$ components, indexed by order $$m$$ ranging from $$-\ell$$ to $$\ell$$. We write $$x^{(\ell_1)}_{m_1}$$ for the $$m_1$$-th component of $$\mathbf{x}^{(\ell_1)}$$.

The tensor product $$\otimes$$ computes all pairwise products of their components:

$$(\mathbf{x}^{(\ell_1)} \otimes \mathbf{y}^{(\ell_2)})_{m_1, m_2} = x^{(\ell_1)}_{m_1} \cdot y^{(\ell_2)}_{m_2}$$

This produces a $$(2\ell_1 + 1) \times (2\ell_2 + 1)$$-dimensional object, e.g., combining two type-1 vectors ($$\ell_1 = \ell_2 = 1$$, each with 3 components) gives $$3 \times 3 = 9$$ values.

For example, let $$\mathbf{x}$$ and $$\mathbf{y}$$ be two ordinary 3D vectors. In the following figure, we decompose $$\mathbf{x}$$ into its three components $$x_1, x_2, x_3$$ along the coordinate axes and similarly for $$\mathbf{y}$$. Multiplying each component of $$\mathbf{x}$$ by each component of $$\mathbf{y}$$ gives the $$3 \times 3$$ matrix shown in the middle.

{% include animation.liquid loading="lazy" path="assets/img/blog/eq_table.webp" still="assets/img/blog/eq_table-still.webp" alt="Two dark arrows in a frame of three numbered axes, each with a colored path of three steps leading to its tip. Between them, a three by three table is filled cell by cell while the matching step of each arrow is highlighted. Then the arrows turn and every number changes." caption="From two arrows to nine products. The colored path to the tip of each arrow shows its steps along axes 1, 2, and 3. The same three numbers are listed on the left of the table for \(\mathbf{x}\) and on top for \(\mathbf{y}\). The cell in row \(a\) and column \(b\) is \(x_a y_b\). Then we turn both arrows by the same \(R\). The axes stay, so the steps change, and with them all nine products." %}

To understand the geometric meaning of these products, let us first restrict both vectors to the plane spanned by the first two coordinate axes. We can visualize each of the four remaining products as the signed area of a rectangle whose side lengths are the absolute values of the corresponding components of $$\mathbf{x}$$ and $$\mathbf{y}$$.

{% include animation.liquid loading="lazy" path="assets/img/blog/eq_area.webp" still="assets/img/blog/eq_area-still.webp" alt="Left: two dark arrows in a plane with two numbered axes. Right: a two by two table whose cells are rectangles, filled one by one. The rectangle of the cell in row 1, column 2 moves into the plane, and the rectangle of the mirrored cell is cut away from it. What remains leans over until it is the parallelogram with the two arrows as sides. Then the arrows turn. The four rectangles change, but the area of the parallelogram stays the same." caption="Each product is the area of a rectangle. Take the rectangle \(x_1 y_2\) and remove the area of the mirrored one, \(x_2 y_1\). What is left has the same area as the parallelogram with the two arrows as sides. When the arrows turn, all four cells change, but this area does not." %}

When we rotate the two vectors, all four products change. We are looking for combinations of them that transform in a simpler way, and the following two have a familiar meaning.

- Summing the diagonal entries gives the **dot product** $$x_1 y_1 + x_2 y_2$$, which vanishes when the two vectors are orthogonal. For example, if $$\mathbf{x}$$ is a constant force and $$\mathbf{y}$$ is a displacement, their dot product is the work done by the force.
- Taking the difference of the off-diagonal entries gives $$x_1 y_2 - x_2 y_1$$, the **signed area** of the parallelogram spanned by the two vectors. This quantity is negative when $$\mathbf{y}$$ is clockwise from $$\mathbf{x}$$ and vanishes for parallel vectors. If $$\mathbf{x}$$ is a lever arm and $$\mathbf{y}$$ is a force, it gives the component of the torque perpendicular to the plane.

Both quantities are invariant to a simultaneous rotation of the two vectors in the plane. The remaining two degrees of freedom have a familiar interpretation as well. The pair $$x_1 y_1 - x_2 y_2$$ and $$x_1 y_2 + x_2 y_1$$ rotates by twice the rotation angle, just as we saw for $$m=2$$ on the circle. In fact, setting both vectors equal to $$(x,y)$$ gives us exactly the pair $$(x^2-y^2,2xy)$$ from the circle.

We would like to find a similar grouping in three dimensions. The sum of the diagonal entries is still the dot product, and we can take the difference of the off-diagonal entries for each of the three pairs of axes. These three differences form the cross product $$\mathbf{x} \times \mathbf{y}$$, which transforms as a vector under 3D rotations.

This leaves $$9 - 1 - 3 = 5$$ numbers to account for. To group them, and to do the same for other degrees, we need to know how the entire table transforms. When we rotate both inputs to the tensor product, the outer product matrix transforms by left- and right-multiplication with Wigner-D matrices:

$$\mathbf{x}^{(\ell_1)} \otimes \mathbf{y}^{(\ell_2)} \;\mapsto\; D^{(\ell_1)}(R)\,\bigl(\mathbf{x}^{(\ell_1)} \otimes \mathbf{y}^{(\ell_2)}\bigr)\,D^{(\ell_2)}(R)^\top$$

In particular, for two 3D vectors, the outer product $$\mathbf{x}\mathbf{y}^\top$$ transforms as $$R\,\mathbf{x}\mathbf{y}^\top R^\top$$.

We would like to ask whether this transformation splits into irreps. Our definition applies to a matrix acting on a vector, so we first vectorize the outer product, stacking its columns into a vector $$\operatorname{vec}(\mathbf{x}^{(\ell_1)} \otimes \mathbf{y}^{(\ell_2)})$$ of dimension $$(2\ell_1+1)(2\ell_2+1)$$. Using the standard identity $$\operatorname{vec}(ABC) = (C^\top \otimes A)\,\operatorname{vec}(B)$$ for the Kronecker product $$\otimes$$, the transformation rule becomes:

$$\begin{aligned}
R \cdot \operatorname{vec}(\mathbf{x}^{(\ell_1)} \otimes \mathbf{y}^{(\ell_2)})
&= \note{gray}{\bigl(D^{(\ell_2)}(R) \otimes D^{(\ell_1)}(R)\bigr)}{new group representation}\;\operatorname{vec}(\mathbf{x}^{(\ell_1)} \otimes \mathbf{y}^{(\ell_2)})
\end{aligned}$$

The Kronecker product $$D^{(\ell_2)}(R) \otimes D^{(\ell_1)}(R)$$ is a new, larger representation matrix of dimension $$(2\ell_1+1)(2\ell_2+1)$$. This is still a valid equivariant representation, since it respects the group structure, but it is reducible whenever both degrees are at least 1: it can be decomposed into smaller, independent blocks.

### The Change-of-Basis Solution

To use the resulting feature as an input to the next layer, we need to identify which linear combinations of its entries transform according to each of the Wigner-D matrices.

Let us derive the decomposition for two 3D vectors. Recall that the trace of the outer product gives the dot product and the differences between its off-diagonal entries give the cross product. This suggests decomposing the matrix into a multiple of the identity, an antisymmetric matrix, and the remaining symmetric traceless matrix.

$$
\begin{aligned}
\mathbf{x}\mathbf{y}^\top ={}& \note{gray}{\tfrac{1}{3}(\mathbf{x} \cdot \mathbf{y})\,I}{degree 0} + \note{gray}{\tfrac{1}{2}\bigl(\mathbf{x}\mathbf{y}^\top - \mathbf{y}\mathbf{x}^\top\bigr)}{degree 1} \\[2.8em]
&+ \note{gray}{\tfrac{1}{2}\bigl(\mathbf{x}\mathbf{y}^\top + \mathbf{y}\mathbf{x}^\top\bigr) - \tfrac{1}{3}(\mathbf{x} \cdot \mathbf{y})\,I}{degree 2, called $S$}
\end{aligned}
$$

How does each term transform when we rotate both input vectors?

- **Degree 0.** The coefficient of the identity matrix is one third of the dot product $$\mathbf{x} \cdot \mathbf{y}$$. Since the dot product is invariant to rotations, the corresponding representation is $$D^{(0)}(R) = 1$$.
- **Degree 1.** The antisymmetric matrix has three independent entries. Collecting the entries at (2,3), (3,1), and (1,2) gives $$\frac{1}{2}\,\mathbf{x} \times \mathbf{y}$$, a vector perpendicular to both inputs whose norm is the area of the triangle spanned by them. This vector transforms according to $$R$$, i.e., $$D^{(1)}(R)$$ up to the ordering of the coordinates.
- **Degree 2.** A symmetric matrix has six independent entries, and the zero-trace constraint leaves us with five degrees of freedom. Recall the visualization of degree-2 spherical harmonics. We can similarly deform a sphere by an amount proportional to $$\hat{\mathbf{n}}^\top S\,\hat{\mathbf{n}}$$ in each unit direction $$\hat{\mathbf{n}}$$. For example, along the first axis, this quantity is simply the (1,1) entry of $$S$$. Under rotation, $$S$$ transforms as $$R S R^\top$$, which rotates the entire surface. As a polynomial in $$\hat{\mathbf{n}}$$, this quantity is quadratic and its Laplacian is twice the trace of $$S$$, i.e., zero. It is therefore a combination of the degree-2 spherical harmonics, and its five coefficients transform according to $$D^{(2)}(R)$$.

The following figure visualizes each of the three terms together with its transformation under rotation.

{% include animation.liquid loading="lazy" path="assets/img/blog/eq_pieces.webp" still="assets/img/blog/eq_pieces-still.webp" alt="Top: the equation. Below it, a three by three table of numbers equal to the sum of three other tables, which appear one by one. Bottom: the object for each table, drawn in the same three numbered axes: two arrows, a ball, one arrow with a colored path to its tip, and a stretched ball. Then everything turns, and only the degree 0 table and its ball stay the same." caption="The table \(\mathbf{x}\mathbf{y}^\top\) as a sum of three tables. The outlined cells can be read off the object below. For the ball and the stretch, they are the colors where axes 1, 2, and 3 come out of the surface: purple where it is pushed out and amber where it is pulled in. For the arrow, they are the three steps to its tip. Then \(\mathbf{x}\) and \(\mathbf{y}\) turn by \(R\), and the bottom line says what happens to each part." %}

Does the same procedure work for other degrees? It does, and this is called the Clebsch-Gordan decomposition for $$SO(3)$$. For the tensor product in our orthonormal bases, we can choose an orthogonal change-of-basis matrix $$\mathbf{C}$$ independent of the rotation such that

$$\begin{aligned}
& R \cdot \operatorname{vec}(\mathbf{x}^{(\ell_1)} \otimes \mathbf{y}^{(\ell_2)}) \\[4pt]
&\quad= \mathbf{C}^{-1}\begin{bmatrix} D^{(\ell'_1)}(R) & 0 & 0 & \cdots \\ 0 & D^{(\ell'_2)}(R) & 0 & \cdots \\ 0 & 0 & D^{(\ell'_3)}(R) & \cdots \\ \vdots & \vdots & \vdots & \ddots \end{bmatrix} \mathbf{C}\;\operatorname{vec}(\mathbf{x}^{(\ell_1)} \otimes \mathbf{y}^{(\ell_2)})
\end{aligned}$$

where the output degrees $$\ell'$$ range from $$\lvert\ell_1 - \ell_2\rvert$$ to $$\ell_1 + \ell_2$$, each appearing exactly once. For our $$\ell_1 = \ell_2 = 1$$ example, the 9D tensor product decomposes into $$D^{(0)} \oplus D^{(1)} \oplus D^{(2)}$$ (dimensions $$1 + 3 + 5 = 9$$).

Why this range? Multiplying two waves on the circle gives the sum and the difference of their frequencies, e.g.,

$$\begin{aligned}
2\cos(m_1\varphi)\cos(m_2\varphi) ={}& \cos((m_1+m_2)\varphi) \\
&+ \cos((m_1-m_2)\varphi).
\end{aligned}$$

Since the order is the frequency around the $$z$$-axis, the products contain no order larger than $$\ell_1 + \ell_2$$, and hence no higher degree. Counting the dimensions tells us where the range stops at the other end. For example, a type-1 and a type-2 feature give $$3 \times 5 = 15$$ products, which is exactly $$3 + 5 + 7$$, i.e., degrees 1, 2, and 3.

Since the same matrix $$\mathbf{C}$$ works for every rotation, we can apply it to the products once and pass the result on to the next layer. This motivates the definition of the Clebsch-Gordan (CG) tensor product $$\otimes_{\text{cg}}$$, which applies the change of basis directly:

$$\operatorname{vec}(\mathbf{x}^{(\ell_1)} \otimes_{\text{cg}} \mathbf{y}^{(\ell_2)}) \;=\; \mathbf{C}\;\operatorname{vec}(\mathbf{x}^{(\ell_1)} \otimes \mathbf{y}^{(\ell_2)})$$

Because $$\mathbf{C}$$ absorbs the change of basis, the CG tensor product transforms by the block-diagonal matrix directly, and each output block is a spherical tensor that transforms by a single Wigner-D matrix:

$$\begin{aligned}
& R \cdot \operatorname{vec}(\mathbf{x}^{(\ell_1)} \otimes_{\text{cg}} \mathbf{y}^{(\ell_2)}) \\[4pt]
&\quad= \begin{bmatrix} D^{(\ell'_1)}(R) & 0 & 0 & \cdots \\ 0 & D^{(\ell'_2)}(R) & 0 & \cdots \\ 0 & 0 & D^{(\ell'_3)}(R) & \cdots \\ \vdots & \vdots & \vdots & \ddots \end{bmatrix} \operatorname{vec}(\mathbf{x}^{(\ell_1)} \otimes_{\text{cg}} \mathbf{y}^{(\ell_2)})
\end{aligned}$$

The following figure compares the representation matrices before and after applying $$\mathbf{C}$$ to the tensor product of two vectors $$\mathbf{x}$$ and $$\mathbf{y}$$. Note that although the entries of the two matrices vary with $$R$$, the block structure on the right remains the same for every rotation. For simplicity, we omit $$\operatorname{vec}$$ in the figure.

{% include animation.liquid loading="lazy" path="assets/img/blog/eq_blocks.webp" still="assets/img/blog/eq_blocks-still.webp" alt="Left: a full nine by nine grid of changing purple and amber cells times a column of nine cells equals another column. Right: a grid with nonzero cells only inside three diagonal blocks of size one, three, and five, times a column split into the same groups. The first cell of the column stays the same during the turn." caption="What a rotation \(R\) does to the nine products. Left: in the original order, any entry of the matrix can be nonzero, so every product mixes with every other. Right: after the change of basis \(C\), the same rotation has three blocks, one for each degree. Each block acts only on its own part of the column. The degree 0 product never changes. The entries inside the blocks change with \(R\), but the zeros outside never do." %}

This is the format the network needs: a direct sum of irreps with independently transforming blocks. To compute one output component at a time, we write out the matrix multiplication. The entries of $$\mathbf{C}$$ are the Clebsch-Gordan coefficients $$C_{(\ell_1, m_1),(\ell_2, m_2)}^{(\ell, m)}$$, where the subscript specifies the two input components and the superscript specifies the output component. They are fixed numbers, computed once and never trained.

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

Hence, we can use each output of the CG tensor product as a spherical tensor in the next layer. In particular, the dot product we considered at the beginning of this section is simply the degree-0 component of the CG tensor product of two type-1 features, up to normalization.

### Computational Considerations

Higher degrees describe finer directional patterns, so we would like to use a large $$L$$. How expensive is it to evaluate the above expression? If we consider all degrees up to $$L$$, there are on the order of $$L^3$$ valid combinations of input and output degrees. For each combination, a dense array of CG coefficients contains $$O(L^3)$$ entries, one for each combination of the three orders. Hence, a naive implementation takes $$O(L^6)$$ operations for a fixed number of channels.

In the case of message passing, we can exploit the fact that one of the inputs is obtained by evaluating the spherical harmonics at a *single* edge direction, i.e., $$Y^{(\ell)}(\hat{\mathbf{r}}_{ij})$$. This observation allows us to reduce the complexity of this operation to $$O(L^3)$$, as proposed in eSCN ([Passaro & Zitnick, 2023](#ref-passaro2023)).

To see this, recall that we are free to rotate the inputs, compute the message, and rotate the output back to the original coordinate system. Which coordinate system would simplify the computation? For each edge, we can choose a rotation $$R$$ that aligns the edge with the $$z$$-axis. Recall that a harmonic of order $$m \neq 0$$ oscillates as we walk around the $$z$$-axis. On the axis itself, there is nowhere to walk, so its value has to be zero. In this coordinate system, only the harmonics with $$m = 0$$ survive, as illustrated below for $$Y_\ell^m(R\,\hat{\mathbf{r}}_{ij})$$.

{% include animation.liquid loading="lazy" path="assets/img/blog/eq_align.webp" still="assets/img/blog/eq_align-still.webp" alt="Left: an arrow from atom i to atom j turns until it lies on the vertical z axis. Right: sixteen bars for the harmonics of degrees zero to three. As the arrow reaches the axis, all bars shrink to zero except the middle bar of each degree." caption="Turning the edge from atom \(i\) to atom \(j\) onto the \(z\) axis. Each bar is one number \(Y_\ell^m(R\,\hat{\mathbf{r}}_{ij})\). When the edge lies on the axis, only the bar with \(m = 0\) survives in each degree." %}

After aligning the edge, we can still rotate the coordinate system around the edge without changing its direction. These rotations form a subgroup of $$SO(3)$$ isomorphic to $$SO(2)$$. Since they leave the edge feature unchanged, they act only on the other input and on the output. As we saw earlier, a rotation around the $$z$$-axis acts independently on each frequency. An output of order $$m$$ can therefore only depend on inputs of orders $$m$$ and $$-m$$.

We have now restricted the orders, but the sum still runs over three degrees: that of the input, that of the edge feature, and that of the output. The degree of the edge feature can be removed as well. In the message passing layer, we will add up the contributions of all edge degrees with learned weights. After the alignment, each edge degree contributes only one fixed number, its $$m=0$$ entry. For a given input degree, output degree, and order, all the edge degrees therefore multiply the same pair of input components, and we can replace their sum by a single pair of learned weights.[^escnweights] eSCN learns these weights directly, so it needs neither the CG coefficients nor the sum over the edge degrees.

For each order, mixing the input and output degrees now takes $$O(L^2)$$ operations. Summing over $$O(L)$$ orders gives $$O(L^3)$$ operations. Transforming the features to the edge-aligned coordinate system and back also takes $$O(L^3)$$ operations, since we apply a separate $$D^{(\ell)}(R)$$ for each degree.

---

## General Architectural Framework

Let us now come back to the GNN layer in the introduction. We wanted to parameterize the message from atom $$j$$ to atom $$i$$ as a function of the feature of atom $$j$$ and the relative displacement $$\mathbf{r}_{ij}$$. We can now explicitly write down this function. The following figure gives an overview of the whole layer, and the rest of this section explains its parts.

{% include figure.liquid loading="lazy" path="assets/img/blog/eq_layer.svg" alt="Diagram of one layer. Brackets mark three equations. The neighbor feature, the direction encoded by spherical harmonics, and a function of the distance enter a product that forms the message. Messages are summed over neighbors. The sum and the atom's own feature enter an update with a linear map and a gate." class="img-fluid rounded bg-white" zoomable=true caption="One spherical equivariant layer, with the three equations above the boxes that compute them. In the message, the neighbor's feature \(\mathbf{h}_j\) meets the geometry of the edge \(\mathbf{r}_{ij}\) in a product \(\otimes_{\mathrm{cg}}\). The direction of the edge enters through spherical harmonics \(Y^{(\ell_f)}\), and its length through a learned function \(W\). After summing over neighbors, we combine the sum with the atom's own feature \(\mathbf{h}_i\) using an equivariant linear map and a gate." %}

### Building Blocks

Before writing down the message, let us fix its inputs. Consider a molecule consisting of atoms indexed by $$i = 1, \ldots, N$$. For each atom, we are given its position $$\mathbf{r}_i \in \mathbb{R}^3$$ and its atom type. We would like to predict a scalar quantity such as the energy, a vector quantity such as the force on each atom, or a higher-order tensor.

We can initialize the node features by embedding each atom type into a learnable vector, similarly to word embeddings in NLP. Note that although we refer to this embedding as a *vector*, none of its entries change under rotation. Hence, we should interpret the embedding as multiple channels of type-0 features.

What information should we include in the edge features? The distance between two atoms is invariant to rotations, so we can apply an arbitrary neural network to this quantity. For the direction, we can use the spherical harmonics introduced earlier.

Let $$\mathbf{h}_j^{(\ell)}$$ denote a type-$$\ell$$ feature of atom $$j$$, and let $$r_{ij} = \lVert \mathbf{r}_j - \mathbf{r}_i \rVert$$ and $$\hat{\mathbf{r}}_{ij} = (\mathbf{r}_j - \mathbf{r}_i) / r_{ij}$$ denote the distance and the direction, respectively. We first combine the node feature and the directional feature using a CG tensor product. Since we know the type of each output, we can collect the terms of the same type and take a weighted sum, where the weights depend on the distance.

> **Equivariant message.** The type-$$\ell$$ part of the message from node $$j$$ to node $$i$$ is:
>
> $$\mathbf{m}_{ij}^{(\ell)} = \sum_{\ell_{\text{in}},\, \ell_f} \note{teal}{W^{(\ell_{\text{in}}, \ell_f, \ell)}(r_{ij})}{distance} \left( \note{purple}{\mathbf{h}_j^{(\ell_{\text{in}})}}{neighbor} \otimes_{\text{cg}} \note{teal}{Y^{(\ell_f)}(\hat{\mathbf{r}}_{ij})}{direction} \right)^{(\ell)}$$
>
> $$Y^{(\ell_f)}(\hat{\mathbf{r}}_{ij})$$ encodes the edge direction as a degree-$$\ell_f$$ spherical harmonic (the "filter" degree), $$\otimes_{\text{cg}}$$ combines neighbor features with this directional encoding, and $$W(r_{ij})$$ is a learnable radial function, which is rotation-invariant because it depends only on distance, not direction. With several channels, $$W(r_{ij})$$ is a matrix that mixes them. The sum runs over the pairs with $$\lvert \ell_{\text{in}} - \ell_f \rvert \leq \ell \leq \ell_{\text{in}} + \ell_f$$.
{: .block-definition }

To verify the equivariance of this layer, consider an arbitrary rotation $$R$$. The distance between the atoms remains the same, and hence the weights remain unchanged. By construction of the CG tensor product, each summand transforms according to the same matrix $$D^{(\ell)}(R)$$. Factoring this matrix out of the sum, we can see that the message is indeed a type-$$\ell$$ spherical tensor for any choice of the learnable parameters.

How does the choice of the filter degree $$\ell_f$$ affect the message? If we set $$\ell_f$$ to zero, the lower and upper bounds on the output degree coincide, and we can only obtain an output of the same type as the input. In particular, starting from the atom type embeddings, we would only obtain scalars. With a degree-1 filter, we can already construct a vector from a scalar feature and the edge direction. The following figure shows which outputs we can reach from each input for the first three filter degrees.

{% include figure.liquid loading="eager" path="assets/img/blog/eq_wiring.svg" alt="Three wiring diagrams between input degrees zero to three on the left and output degrees zero to three on the right. With filter degree zero the lines are horizontal. With filter degrees one and two, each input connects to a wider range of outputs." class="img-fluid rounded" zoomable=true caption="Each line is an allowed product. It goes from the input degree \(\ell_{\text{in}}\) on the left to an output degree \(\ell\) on the right that satisfies the rule at the top, with degree 0 in the first row and degree 3 in the last. Dark lines are the paths into degree 1. (a) A filter of degree 0 carries no direction, and each degree stays where it is. (b) A filter of degree 1 connects neighboring degrees. A scalar can only become a vector. (c) A filter of degree 2 reaches further." %}

As in the standard GNN, the messages are then summed over all neighbors $$\mathcal{N}(i)$$ to give $$\mathbf{m}_i^{(\ell)} = \sum_{j \in \mathcal{N}(i)} \mathbf{m}_{ij}^{(\ell)}$$, which updates the node features. Summation is a natural choice for aggregation because it commutes with rotation.

To see what information this aggregation retains, consider the first layer in which all the neighboring atoms have the same scalar feature. For simplicity, let us ignore the distances and set the scalar weights, including the normalization factors, such that atom $$i$$ receives the following message for each degree.

$$\mathbf{m}_i^{(\ell)} = \sum_{j \in \mathcal{N}(i)} Y^{(\ell)}(\hat{\mathbf{r}}_{ij})$$

How much can we infer about the relative positions of the neighbors from these messages? We can visualize the information retained by the layer by using $$\mathbf{m}_i^{(\ell)}$$ as the coefficients of a function on the sphere, i.e., $$\sum_{\ell} \mathbf{m}_i^{(\ell)} \cdot Y^{(\ell)}(\hat{\mathbf{r}})$$. This choice of coefficients is natural. As in a Fourier series, we obtain the coefficients of a function by multiplying it with each basis function and integrating over the sphere. For a sharp spike at $$\hat{\mathbf{r}}_{ij}$$, the integral picks the value at the spike, i.e., $$Y^{(\ell)}(\hat{\mathbf{r}}_{ij})$$. The message therefore describes a sum of spikes, one pointing at each neighbor, and the maximum degree $$L$$ decides how sharply we can draw them.

The bars in the following figure correspond to the individual coefficients. When we rotate the neighbors by $$R$$, each group of coefficients is multiplied by $$D^{(\ell)}(R)$$. As we saw in the spherical harmonics example, this is equivalent to rotating the function by $$R$$.

{% include animation.liquid loading="lazy" path="assets/img/blog/eq_neighbors.webp" still="assets/img/blog/eq_neighbors-still.webp" alt="Three panels with the same three teal neighbors turning around a center. With degrees up to one the central shape is a rounded blob. With degrees up to two it is elongated. With degrees up to four it has one clear lobe pointing at each neighbor. Below each shape, bars show the four, nine, or twenty-five numbers that describe it." caption="What atom \(i\), at the center, receives from its neighbors \(j = 1, 2, 3\) (teal) in the first layer. The distance from the center is the size of the pattern in that direction, scaled separately in each panel, and amber marks negative values. With degrees up to 1, the atom knows only the average direction. With degrees up to 4, it can tell the three neighbors apart." %}

If we only consider degrees 0 and 1, we obtain the number of neighbors and the sum of the unit direction vectors, up to constant factors. Many different configurations can give the same sum. In the above example, as we increase $$L$$ to 4, we can distinguish the three individual directions.

How does this help us predict a scalar quantity such as the energy? A linear layer cannot turn a higher-degree feature into a scalar, but a product can. For example, the squared norm $$\lVert\mathbf{m}_i^{(\ell)}\rVert^2$$ is invariant to rotations. If we expand the square, we obtain one term for each pair of neighbors $$j$$ and $$k$$, which depends only on the angle $$\theta_{jk}$$ between them. For $$\ell = 1$$, the term is proportional to $$\cos\theta_{jk}$$, and for $$\ell = 2$$, to $$3\cos^2\theta_{jk} - 1$$. Hence, each additional degree provides the scalar features with a new measurement of the bond angles.

### Nonlinearities and Output

One remaining issue is the choice of activation function in the node update. Consider applying ReLU to a vector $$(1,0,0)$$. If we first apply ReLU and then rotate the vector by 180 degrees around the $$z$$-axis, we obtain $$(-1,0,0)$$. If we reverse the order of these two operations, we obtain the zero vector. Hence, applying ReLU independently to the components of a type-1 feature breaks equivariance. The same issue arises for higher degrees.

For type-0 features, we can use any standard activation function since the inputs are invariant to rotations. One option is therefore to apply nonlinearities only to the scalar features and use linear operations for the higher-degree features.

You might wonder whether we have already introduced a nonlinearity by taking the CG tensor product. Note that in the above message passing layer, one of the two inputs, $$Y^{(\ell_f)}(\hat{\mathbf{r}}_{ij})$$, is independent of the node features. Hence, for fixed atomic positions, the message is still linear in $$\mathbf{h}_j$$.

How can we introduce a nonlinearity for a higher-degree feature while preserving equivariance? A commonly used approach is to multiply the entire feature by a scalar that depends on the input. This is called a *gated nonlinearity*. Given a rotation-invariant scalar $$s$$, we update the feature as follows.

$$\mathbf{h}^{(\ell)} \leftarrow \sigma(s) \cdot \mathbf{h}^{(\ell)}$$

where $$\sigma$$ is an activation function such as sigmoid or SiLU. For example, we can use a type-0 feature produced by the same layer or the norm $$\lVert\mathbf{h}^{(\ell)}\rVert$$ as $$s$$. Since the value of the gate is unchanged by rotation, we can apply the same scaling factor before or after rotating the feature. We can also introduce nonlinearities by taking CG tensor products between two learned features.

We can now write down the node update $$\psi$$ from the introduction. It combines the previous feature of the atom with the aggregated message. Both have type $$\ell$$, so we can mix their channels linearly and then apply the gate.

$$\mathbf{h}_i'^{(\ell)} = \note{amber}{\sigma\bigl(s_i^{(\ell)}\bigr)}{gate}\,\bigl(\note{gray}{\mathbf{h}_i^{(\ell)} A^{(\ell)}}{previous feature} + \note{indigo}{\mathbf{m}_i^{(\ell)} B^{(\ell)}}{message}\bigr)$$

Here, $$A^{(\ell)}$$ and $$B^{(\ell)}$$ are learned matrices acting on the channels, i.e., the columns of the feature, and $$s_i^{(\ell)}$$ is a scalar feature. This completes the layer in the figure at the start of this section. A network repeats this layer several times.

It remains to turn the features of the last layer into a prediction. The output layer depends on the target quantity. For invariant quantities such as total energy, the model uses type-0 features and sums over atoms to obtain one scalar. For equivariant quantities such as atomic forces, the model can either use type-1 features directly or compute forces as the negative gradient of the predicted energy: $$\mathbf{F}_i = -\nabla_{\mathbf{r}_i} E$$.

Does the gradient of an invariant energy rotate as a force should? Moving an atom by $$R\,\mathbf{d}$$ in the rotated molecule changes the energy by the same amount as moving it by $$\mathbf{d}$$ in the original one. Hence, the direction in which the energy decreases fastest rotates along with the molecule, i.e., $$\mathbf{F}_i(R\,\mathbf{x}) = R\,\mathbf{F}_i(\mathbf{x})$$. This approach has another advantage. The work done by these forces is exactly the decrease in the predicted energy, so moving the atoms around and back to where they started yields zero net work. Such forces are called *conservative*. In a molecular dynamics simulation, this prevents the molecule from steadily gaining or losing energy because of the model. The price is that we need to backpropagate through the energy prediction.

---

## Modern Architectures

Existing architectures differ mainly in which operations of the above layer they modify.

- **Tensor Field Networks** (<span id="cite-thomas2018"></span>[Thomas et al., 2018](#ref-thomas2018)) use spherical tensors for node features and combine them with spherical harmonics and learnable radial functions on the edges using CG tensor products.
- **NequIP** (<span id="cite-batzner2022"></span>[Batzner et al., 2022](#ref-batzner2022)) used equivariant message passing for interatomic potentials, with energies as invariant outputs and forces obtained from the energy gradient. Its main contribution was showing that rotational equivariance improves data efficiency for molecular force fields.
- **MACE** (<span id="cite-batatia2022"></span>[Batatia et al., 2022](#ref-batatia2022)) takes CG tensor products of the aggregated messages. To see why this is useful, consider multiplying two sums over neighbors. Expanding the product, we obtain terms involving two different neighbors and the central atom, allowing us to model many-body interactions within a single layer.
- **Equiformer** (<span id="cite-liao2023"></span>[Liao & Smidt, 2023](#ref-liao2023)) combined equivariant tensor features with transformer-style attention. The attention weights decide how strongly neighboring atoms interact, while the feature updates still respect the rotation law.
- **eSCN** (<span id="cite-passaro2023"></span>[Passaro & Zitnick, 2023](#ref-passaro2023)) exploits the freedom to choose a coordinate system for each edge. As discussed above, this allows us to replace the $$SO(3)$$ convolution with a more efficient $$SO(2)$$ computation and use higher-degree features.

Coming back to the example in the introduction, suppose we train the network on a single orientation of a molecule. We can now explain why the force prediction error of the equivariant model remains constant as we rotate the molecule. At every layer, we know how each feature transforms, regardless of the learned parameters. In particular, the predicted and ground-truth forces are multiplied by the same rotation matrix, which preserves the norm of their difference.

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

[^irreps]: The term "irreps" is short for "irreducible representations," i.e., representations that cannot be decomposed into smaller independent blocks. In some of the literature, features built from irreps are called "irreps features" and the corresponding layers "irreps-based equivariant layers." Here we work with finite-dimensional continuous representations of the rotation groups $$SO(2)$$ and $$SO(3)$$ over the real numbers. For these groups, every invariant subspace has an invariant complement, so we can keep splitting off independent blocks until each is irreducible.

[^realsh]: We use real spherical harmonics here, which are real-valued linear combinations of the complex spherical harmonics. Most equivariant neural network libraries use real spherical harmonics because they avoid complex arithmetic while maintaining all the essential transformation properties. The Wigner-D matrices in this post are the real versions, too.

[^indexing]: Throughout this post, subscript indices on a matrix symbol denote its entries (e.g., $$D^{(\ell)}_{mm'}(R)$$ is the $$(m, m')$$-th entry of $$D^{(\ell)}(R)$$), and subscript indices on a vector symbol denote its components (e.g., $$x^{(\ell)}_m$$ is the $$m$$-th component of $$\mathbf{x}^{(\ell)}$$).

[^sphericaltensor]: The term "spherical tensor" comes from physics, where it refers to a set of quantities that transform under rotations according to a Wigner-D matrix of a specific degree. In the equivariant neural network literature, these are also called "steerable features" (because we can predict, or "steer," exactly how they change under any rotation) or simply "type-$$\ell$$ features."

[^physicsh]: From a physics standpoint, spherical harmonics are the eigenstates of angular momentum operators acting on the function space of the sphere. Angular momentum operators describe infinitesimal rotations, which is why the transformation of spherical harmonics under finite rotations is so well-behaved.

[^norm]: With an orthogonal $$\mathbf{C}$$, the two outputs are $$\mathbf{x} \cdot \mathbf{y} / \sqrt{3}$$ and $$\mathbf{x} \times \mathbf{y} / \sqrt{2}$$. Each block is fixed only up to a sign, and libraries also differ in how they normalize the blocks. Because a learned weight multiplies every block, these choices do not change what the network can express.
[^escnweights]: There are two weights because a linear map of the pair $$(m, -m)$$ that commutes with rotations around the edge is itself a rotation combined with a scaling, and this has two free parameters. For $$m = 0$$, one weight suffices.
