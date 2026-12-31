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

What happens to this layer when we rotate the molecule? Let us start with the sum. Suppose each neighbor sends a 3D vector. If rotating the molecule by $$R$$ rotates every message by $$R$$, the sum automatically rotates in the same way.

$$\sum_{j\in\mathcal{N}(i)} R\,\mathbf{m}_{ij} = R\sum_{j\in\mathcal{N}(i)} \mathbf{m}_{ij}$$

The sum is also independent of the order in which we list the neighbors. Hence, we can keep it as it is. The question is how to make the message function $$\phi$$ produce vectors that rotate this way in the first place. The same question applies to the node update $$\psi$$ and the final readout.

A standard choice of $$\phi$$ does not have this property. For example, suppose we use a multilayer perceptron (MLP) to map a 3D vector to another 3D vector. In general, rotating the input and applying the MLP gives a different result from applying the MLP and rotating the output. We would like the two results to coincide for any rotation. This motivates the following definition.

> **Equivariance.** A function $$\phi$$ is equivariant with respect to a symmetry, such as rotation, if transforming the input and then applying $$\phi$$ gives the same result as applying $$\phi$$ first and then transforming the output. For example, if we rotate a molecule $$\mathbf{x}$$ by a rotation $$R$$ and then predict forces, we should obtain the same result as predicting forces first and then rotating them:
>
> $$\note{gray}{\phi(R\,\mathbf{x})}{rotate, then predict} = \note{gray}{R\,\phi(\mathbf{x})}{predict, then rotate} \quad \text{for every rotation } R$$
>
> If the output is a single number such as an energy, rotating it does nothing, and we call $$\phi$$ invariant: $$\phi(R\,\mathbf{x}) = \phi(\mathbf{x})$$. We will state this for general features once we have introduced representations.
{: .block-definition }

**A spherical equivariant layer uses the same message passing procedure.** We keep the same neighbors and the same sum. What changes is how we parameterize the two learnable functions, which now have to be equivariant.

{% include figure.liquid loading="eager" path="assets/img/blog/eq_message_passing.svg" alt="Three neighbors send messages to atom i, which adds them and updates its feature. The standard and spherical GNN rows have identical arrows and neighbor sums. The spherical GNN uses rotation-equivariant functions for the edge message and the atom update." class="img-fluid rounded" zoomable=true caption="One round of message passing. Both rows use the same neighbor sum (teal). In the spherical GNN, the message function \(\phi_{\mathrm{eq}}\) and the subsequent node update \(\psi_{\mathrm{eq}}\) (purple) respect rotations." %}

What do we gain from this? As an example, consider two models trained to predict the forces acting on the atoms of a toy molecule connected by springs. Both models were trained on 6,000 small random distortions of the molecule, all of them in the same upright orientation. In the following figure, we take one distorted molecule $$\mathbf{x}$$, gradually rotate it, and compare the predictions $$\phi(R\,\mathbf{x})$$ of the two models with the ground truth.

{% include animation.liquid path="assets/img/blog/eq_forces.webp" still="assets/img/blog/eq_forces-still.webp" alt="Top: a small upright molecule labeled x with its forces, and an arrow labeled turn by R. Middle: the turned molecule R x in two panels. On the left, the teal arrows turn with the molecule. On the right, the red arrows grow and point in wrong directions. Bottom: the force error stays near zero for the left model and rises to about 360 percent for the right one." caption="Top: the upright molecule \(\mathbf{x}\) with its forces. Middle: the turned molecule \(R\,\mathbf{x}\) with the forces \(\phi(R\,\mathbf{x})\) from each model. The equivariant layer is the kind built in this post, and its arrows are the upright ones turned by \(R\). The plain network has two hidden layers. Its arrows should match the gray ones, which are the true forces. It reads a turned molecule as a badly distorted one, and after a large turn it pulls the atoms back toward where they used to be. Bottom: the difference between the predicted and the true forces, relative to the size of the true forces, for each angle. Equivariance makes this curve flat. It is also close to zero because the layer predicts the upright forces well." %}

Note that the equivariant model has never seen the rotated configurations during training either. Once it correctly predicts the forces for $$\mathbf{x}$$, the predictions for *all* the rotated configurations are determined by equivariance. Of course, if the prediction for the original configuration is inaccurate, rotating the molecule will simply rotate the error as well.

To build such a layer, we first need to know how features other than forces should rotate. In the following figures, I use the same notation as in the equations. Most of the animations apply a rotation $$R$$, and I will mention it when they show something else.

## How Features Rotate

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

The same idea applies in three dimensions. In our energy and force example, the two blocks were already visible. The energy is irreducible because it is one-dimensional. The force is irreducible because the rotations of any nonzero vector span all of $$\mathbb{R}^3$$.

What are the other irreducible representations (irreps) of $$SO(3)$$? On the circle, we found one for each frequency $$m$$. In three dimensions, there is one for each *degree* $$\ell=0,1,2,\ldots$$, and it has dimension $$2\ell+1$$. Up to a change of basis, this list is complete, and every finite-dimensional continuous representation of $$SO(3)$$ is a direct sum of irreps from it. The matrix of the $$\ell$$-th irrep is called the **Wigner-D matrix** $$D^{(\ell)}(R)$$. We can therefore build all our features from the following blocks.

> **Type-$$\ell$$ feature.** A type-$$\ell$$ feature is a vector $$\mathbf{f}^{(\ell)} \in \mathbb{R}^{2\ell+1}$$ that transforms under a rotation $$R$$ by the $$\ell$$-th irrep:
>
> $$\mathbf{f}^{(\ell)} \mapsto D^{(\ell)}(R) \, \mathbf{f}^{(\ell)}$$
>
> In physics, it is called a *spherical tensor* of degree $$\ell$$.[^sphericaltensor]
{: .block-definition }

The energy is a type-0 feature with $$D^{(0)}(R)=1$$, and the force is a type-1 feature with $$D^{(1)}(R)=R$$. The next one has five components. What does a type-2 feature look like, and how can we compute one from the positions of the atoms?

---

## Spherical Harmonics

On the circle, multiplying the coordinates of a direction gave us a new representation. Let us repeat the same steps in three dimensions. Write the relative displacement as its length times a unit direction $$\hat{\mathbf{r}}=(x,y,z)$$. We now have six quadratic products $$x^2,y^2,z^2,xy,yz,xz$$. As on the circle, one combination is constant, namely $$x^2+y^2+z^2=1$$, which is a type-0 feature. This leaves five numbers, exactly as many as a type-2 feature has.

We can choose them as the three cross terms $$xy,yz,xz$$ and two combinations of squares, $$3z^2-1$$ and $$x^2-y^2$$. When we rotate the direction, each of these becomes a combination of the same five, just as $$\cos(2\phi)$$ and $$\sin(2\phi)$$ only mixed with each other.[^laplacian] They are examples of **spherical harmonics**, the analogue of circular harmonics on the unit sphere $$S^2$$.

The real spherical harmonics $$Y_\ell^m$$ form a complete orthonormal basis for square-integrable real functions on $$S^2$$.[^realsh] Each $$Y_\ell^m: S^2 \to \mathbb{R}$$ takes a direction and returns a real number. They are indexed by the degree $$\ell \geq 0$$ and the order $$-\ell \leq m \leq \ell$$, so there are $$2\ell + 1$$ of them for each degree.

The order $$m$$ is the frequency we saw on the circle. If we walk once around the $$z$$-axis and denote the angle around it by $$\varphi$$, then $$Y_\ell^m$$ changes as $$\cos(m\varphi)$$ for $$m \geq 0$$ and as $$\sin(\lvert m\rvert\varphi)$$ for $$m < 0$$. For example, $$x^2-y^2$$ and $$xy$$ are proportional to $$\cos 2\varphi$$ and $$\sin 2\varphi$$, corresponding to $$m = 2$$ and $$m = -2$$. Hence, a rotation around the $$z$$-axis by $$\alpha$$ only mixes the orders $$m$$ and $$-m$$, using the same $$2\times 2$$ matrix with angle $$m\alpha$$ as before. This will later allow us to compute messages efficiently. A rotation around any other axis generally mixes all $$2\ell+1$$ orders of a degree.

We can draw a spherical harmonic in much the same way as we drew a wave on the circle. For each unit direction $$\hat{\mathbf{r}}$$, we draw a radius proportional to $$\lvert Y_\ell^m(\hat{\mathbf{r}})\rvert$$. Again, purple means positive and amber means negative. We scale each shape so that its longest radius has the same length. The following figure shows all spherical harmonics up to degree three, one row for each degree.

{% include animation.liquid loading="lazy" path="assets/img/blog/eq_harmonics.webp" still="assets/img/blog/eq_harmonics-still.webp" alt="Sixteen real spherical harmonics grouped by degree and order. Two views of the x harmonic track its positive tip as it turns with the x-axis about the vertical z-axis. The overhead view measures the angle from a dashed starting line." caption="Every real spherical harmonic up to degree three. The two insets follow the same point on the \(x\) harmonic. At left we look down the \(z\)-axis and measure the turn from the dashed line. At right we see the same turn from the viewpoint used for the table. Each formula is given up to a positive factor and uses \(x^2+y^2+z^2=1\). A higher degree has more lobes, so it resolves finer differences in direction." %}

What is rotating in this figure? Imagine putting each shape on a turntable with the $$x$$- and $$y$$-axes drawn on it. As the turntable spins about the vertical $$z$$-axis, the shape and its axes turn together. This lets us see the same function from different sides. For example, the purple tip of the shape labeled $$x$$ always points along the positive $$x$$-axis, so its formula in these coordinates does not change.

The $$\ell=2$$ row contains the five functions we just found. The three harmonics in the $$\ell=1$$ row are proportional to the Cartesian coordinates, in the order $$(y,z,x)$$ as $$m$$ goes from $$-1$$ to $$1$$. This ordering is worth remembering when reading library code.

### Wigner-D Matrices

We said that a rotation mixes the functions in a row only with one another. Let us write this down. We collect the values in one row into a vector

$$Y^{(\ell)}(\hat{\mathbf{r}}) = \bigl(Y_\ell^{-\ell}(\hat{\mathbf{r}}),\ldots,Y_\ell^\ell(\hat{\mathbf{r}})\bigr)^\top.$$

> **Spherical harmonics are type-$$\ell$$ features.** Evaluating the degree-$$\ell$$ spherical harmonics at a rotated direction is the same as multiplying their values at the original direction by the Wigner-D matrix:
>
> $$\note{gray}{Y^{(\ell)}(R\,\hat{\mathbf{r}})}{rotate, then evaluate} = \note{gray}{D^{(\ell)}(R)\,Y^{(\ell)}(\hat{\mathbf{r}})}{evaluate, then rotate}$$
>
> Spherical harmonics of different degrees never mix.[^physicsh]
{: .block-lemma }

This is the three-dimensional version of the pair $$(\cos(m\phi),\sin(m\phi))$$, which rotates by $$m\alpha$$ when the direction rotates by $$\alpha$$. It answers our question of how to compute a type-$$\ell$$ feature. We take the direction from atom $$i$$ to atom $$j$$ and evaluate one row of harmonics.

The irreps are only defined up to a change of basis, and from now on we use the basis given by the harmonics. In this basis, $$D^{(1)}(R)$$ is the rotation matrix $$R$$ with its rows and columns in the order $$(y,z,x)$$, and $$D^{(2)}(R)$$ is a $$5\times5$$ matrix. Every $$D^{(\ell)}(R)$$ is orthogonal because the harmonics are orthonormal and a rotation preserves the inner product of functions on the sphere.

### Features as Functions on the Sphere

The features inside a network are usually not harmonics evaluated at a single direction. For example, suppose atom $$i$$ adds the unit vectors pointing to two neighbors that form a right angle. The sum is longer than a unit vector by a factor of $$\sqrt{2}$$, so it is not the direction to any neighbor. It is still a type-1 feature. How should we picture a general type-$$\ell$$ feature?

On the circle, we used the two coefficients $$(a,b)$$ to describe a wave. Similarly, we can use the $$2\ell+1$$ components of a feature as the coefficients of a function on the sphere, $$\sum_m f_m^{(\ell)}\,Y_\ell^m(\hat{\mathbf{r}})$$. To see this function for $$\ell=2$$, let us start with a unit sphere and add the value of the function to the radius in each direction.

$$\rho(\hat{\mathbf{r}}) = 1 + \sum_{m=-2}^{2} f_m^{(2)}\, Y_2^m(\hat{\mathbf{r}})$$

A positive value pushes the surface out, and a negative value pulls it in. In the following figure, each panel varies one of the five components and keeps the other four at zero.

{% include animation.liquid loading="lazy" path="assets/img/blog/eq_stretch.webp" still="assets/img/blog/eq_stretch-still.webp" alt="Five panels show the five degree-two harmonics deforming a sphere, one per panel. In the middle, the sphere stretches along the vertical axis for a positive coefficient and flattens for a negative one." caption="The five ways to stretch a sphere. The five panels correspond to the five degree-two harmonics, from \(m=-2\) to \(m=2\). The axes stay fixed. In the middle panel, a positive coefficient stretches the sphere along \(z\), and a negative one flattens it." %}

To see what is special about degree 2, let us compare one harmonic from each degree. The degree-0 harmonic is constant, so it expands the sphere uniformly. The degree-1 harmonic $$z$$ is positive at the north pole and negative at the south pole. It pushes one pole out and pulls the other in, which for a small coefficient simply shifts the sphere upward. The degree-2 harmonic $$3z^2-1$$ in the middle panel has the same sign at both poles and the opposite sign at the equator. With a positive coefficient, it pushes both poles out and pulls the equator in, so the sphere is stretched along the $$z$$-axis. With a negative coefficient, the sphere is flattened.

The other four panels follow the same pattern along different lines. For example, $$x^2-y^2$$ in the last panel pushes the sphere out at both ends of the $$x$$-axis and pulls it in at both ends of the $$y$$-axis. In short, a type-1 feature describes an arrow, which distinguishes the two ends of a line, whereas a type-2 feature describes a stretch, which treats them equally. Higher degrees give finer patterns. For example, the degree-3 harmonic $$xyz$$ pushes out four octants of the sphere and pulls in the other four.

What happens to the shape when we multiply its five components by $$D^{(\ell)}(R)$$? As on the circle, we rotate a function by evaluating the original one at $$R^{-1}\hat{\mathbf{r}}$$. Since $$D^{(\ell)}(R)$$ is orthogonal, we obtain

$$\note{gray}{\mathbf{f}^\top Y^{(\ell)}(R^{-1}\hat{\mathbf{r}})}{rotated function} = \mathbf{f}^\top D^{(\ell)}(R)^\top\, Y^{(\ell)}(\hat{\mathbf{r}}) = \bigl(\note{purple}{D^{(\ell)}(R)\,\mathbf{f}}{rotated feature}\bigr)^\top Y^{(\ell)}(\hat{\mathbf{r}}).$$

Hence, rotating the feature is the same as rotating the shape it describes.

Let us check this on the middle panel. The upright shape $$Y_2^0$$ has the coefficients $$\mathbf{e}_0=(0,0,1,0,0)^\top$$ in the order $$m=-2,\ldots,2$$. After a rotation, the coefficients should be $$\mathbf{c}=D^{(2)}(R)\,\mathbf{e}_0$$. The following figure compares the rotated shape with the sum of the five harmonics weighted by $$\mathbf{c}$$.

{% include animation.liquid loading="lazy" path="assets/img/blog/eq_mix.webp" still="assets/img/blog/eq_mix-still.webp" alt="The tilted shape at upper left is reconstructed at upper right by adding the five weighted degree-two harmonics in the middle row. At the bottom, the five weights match the outlined middle column of the Wigner-D matrix, selected by the basis vector for the upright shape." caption="A rotated \(Y_2^0\) as a linear combination of the five degree-two harmonics. Compare the tilted shape on the left with the sum on the right. The numbers under the five terms are the entries of \(\mathbf{c}=D^{(2)}(R)\mathbf{e}_0\), shown below. As \(R\) varies, the weights change and the two shapes continue to match." %}

The rotated shape is at the upper left. The stretch that originally pointed along the $$z$$-axis now points along the dark rod. In the upper right, we start with a sphere and add the five terms in the middle row, and we recover the same tilted shape. The bottom row computes the coefficients. Since the only nonzero entry of $$\mathbf{e}_0$$ is the middle one, the multiplication simply picks out the middle column of $$D^{(2)}(R)$$, which is outlined. No matter how we tilt the shape, five numbers are enough to describe it.

### Stacking Degrees and Channels

A single type is rarely enough, as the energy and the force already have different types. We therefore let the feature of an atom contain one block for each degree up to a maximum degree $$L$$. This is the direct sum we encountered earlier, and each block transforms by its own Wigner-D matrix.

$$\mathbf{f} = \mathbf{f}^{(0)} \oplus \mathbf{f}^{(1)} \oplus \mathbf{f}^{(2)} \oplus \cdots \oplus \mathbf{f}^{(L)}$$

For example, the energy and the force together form $$\mathbf{f}^{(0)} \oplus \mathbf{f}^{(1)}$$.

We also use multiple copies of the same type, which we refer to as *channels*. For example, with 64 type-1 features at each atom, we can store them in a matrix of shape $$(3, 64)$$. Rotating the molecule multiplies each of the 64 columns by the same rotation matrix.

---

## Clebsch-Gordan Tensor Products

We can now turn the direction to a neighbor into a feature of any type. However, the message $$\phi(\mathbf{h}_j,\mathbf{r}_{ij})$$ also depends on the feature $$\mathbf{h}_j$$ of the neighbor. How can we combine two features so that the result again consists of type-$$\ell$$ features?

Let us first try a linear layer. Consider a linear map from a vector $$\mathbf{v}$$ to a scalar, i.e., $$\mathbf{a}^\top\mathbf{v}$$. If the output does not change when we rotate $$\mathbf{v}$$, the vector $$\mathbf{a}$$ cannot point in any particular direction, so it has to be zero. Similarly, a matrix that maps vectors to vectors cannot treat one direction differently from another, so it can only scale all of them equally. In general, Schur's lemma tells us that an equivariant linear map between two irreps is zero if their degrees differ and a multiple of the identity if they are equal. Hence, an equivariant linear layer can mix the channels of a given type, but it cannot transfer information across types.

A product of two features is not restricted in this way. For example, the dot product of two vectors does not change when we rotate both of them.

$$(R\mathbf{x})^\top(R\mathbf{y}) = \mathbf{x}^\top R^\top R\,\mathbf{y} = \mathbf{x}^\top\mathbf{y}$$

We have combined two type-1 features to obtain a type-0 feature. The dot product multiplies matching components and adds the results. What do we obtain if we allow products of any pair of components?

### From Nine Products to Three Features

Two vectors $$\mathbf{x}$$ and $$\mathbf{y}$$ have $$3\times 3=9$$ pairs of components. Their products are the entries of the matrix $$\mathbf{x}\mathbf{y}^\top$$, which the following figure fills in one by one.

{% include animation.liquid loading="lazy" path="assets/img/blog/eq_table.webp" still="assets/img/blog/eq_table-still.webp" alt="Two dark arrows in a frame of three numbered axes, each with a colored path of three steps leading to its tip. Between them, a three by three table is filled cell by cell while the matching step of each arrow is highlighted. Then the arrows turn and every number changes." caption="From two arrows to nine products. The colored path to the tip of each arrow shows its steps along axes 1, 2, and 3. The same three numbers are listed on the left of the table for \(\mathbf{x}\) and on top for \(\mathbf{y}\). The cell in row \(a\) and column \(b\) is \(x_a y_b\). Then we turn both arrows by the same \(R\). The axes stay, so the steps change, and with them all nine products." %}

Each cell multiplies one step along the path to $$\mathbf{x}$$ by one step along the path to $$\mathbf{y}$$. When we rotate both vectors by $$R$$, the matrix becomes $$R\,\mathbf{x}\mathbf{y}^\top R^\top$$, and all nine products change.

We have seen this situation before. On the circle, the three products $$x^2$$, $$xy$$, and $$y^2$$ all changed as well, until we combined them into a scalar and a pair that rotates by twice the angle. Can we group the nine products in the same way? One combination is already known. The sum of the diagonal is the dot product. The differences between mirrored cells are familiar, too. They are the components of the cross product $$\mathbf{x}\times\mathbf{y}$$, e.g., $$x_1y_2-x_2y_1$$. This suggests splitting the matrix into a multiple of the identity, an antisymmetric matrix, and whatever is left.

$$
\begin{aligned}
\mathbf{x}\mathbf{y}^\top ={}& \note{gray}{\tfrac{1}{3}(\mathbf{x} \cdot \mathbf{y})\,I}{degree 0} + \note{gray}{\tfrac{1}{2}\bigl(\mathbf{x}\mathbf{y}^\top - \mathbf{y}\mathbf{x}^\top\bigr)}{degree 1} \\[2.8em]
&+ \note{gray}{\tfrac{1}{2}\bigl(\mathbf{x}\mathbf{y}^\top + \mathbf{y}\mathbf{x}^\top\bigr) - \tfrac{1}{3}(\mathbf{x} \cdot \mathbf{y})\,I}{degree 2, called $S$}
\end{aligned}
$$

The following figure shows the three terms and what each of them does when we rotate the two vectors.

{% include animation.liquid loading="lazy" path="assets/img/blog/eq_pieces.webp" still="assets/img/blog/eq_pieces-still.webp" alt="Top: the equation. Below it, a three by three table of numbers equal to the sum of three other tables, which appear one by one. Bottom: the object for each table, drawn in the same three numbered axes: two arrows, a ball, one arrow with a colored path to its tip, and a stretched ball. Then everything turns, and only the degree 0 table and its ball stay the same." caption="The table \(\mathbf{x}\mathbf{y}^\top\) as a sum of three tables. The outlined cells can be read off the object below. For the ball and the stretch, they are the colors where axes 1, 2, and 3 come out of the surface: purple where it is pushed out and amber where it is pulled in. For the arrow, they are the three steps to its tip. Then \(\mathbf{x}\) and \(\mathbf{y}\) turn by \(R\), and the bottom line says what happens to each part." %}

Each column shows one term, with its matrix at the top and the object it describes at the bottom.

- **Degree 0.** The only number here is $$\mathbf{x} \cdot \mathbf{y}$$, shown as a ball. It does not change under rotation.
- **Degree 1.** The antisymmetric matrix has three independent entries, which form the vector $$\frac{1}{2}\,\mathbf{x} \times \mathbf{y}$$. When we rotate $$\mathbf{x}$$ and $$\mathbf{y}$$, their cross product rotates with them.
- **Degree 2.** The remaining matrix $$S$$ is symmetric and has zero trace, which leaves $$6-1=5$$ independent entries. To draw it, we push the surface of a sphere out by an amount proportional to $$\hat{\mathbf{n}}^\top S\,\hat{\mathbf{n}}$$ in each unit direction $$\hat{\mathbf{n}}$$. This is a quadratic function of $$\hat{\mathbf{n}}$$ whose constant part vanishes because the trace is zero. It is therefore a combination of the five degree-2 harmonics, and $$S$$ is a type-2 feature.

Thus, the nine products of two type-1 features consist of one type-0, one type-1, and one type-2 feature, with $$1+3+5=9$$.

### The General Rule

Does the same procedure work for other degrees? Two features $$\mathbf{x}^{(\ell_1)}$$ and $$\mathbf{y}^{(\ell_2)}$$ have $$(2\ell_1+1)(2\ell_2+1)$$ products $$x^{(\ell_1)}_{m_1}\,y^{(\ell_2)}_{m_2}$$.[^indexing] The list of all these products is called their **tensor product** $$\mathbf{x}^{(\ell_1)}\otimes\mathbf{y}^{(\ell_2)}$$. It always splits into one feature of each type from $$\lvert\ell_1-\ell_2\rvert$$ to $$\ell_1+\ell_2$$.

Why this range? Multiplying two waves on the circle gives the sum and the difference of their frequencies, e.g.,

$$\begin{aligned}
2\cos(m_1\varphi)\cos(m_2\varphi) ={}& \cos((m_1+m_2)\varphi) \\
&+ \cos((m_1-m_2)\varphi).
\end{aligned}$$

Since the order is the frequency around the $$z$$-axis, the products contain no order larger than $$\ell_1 + \ell_2$$, and hence no higher degree. Counting the dimensions tells us where the range stops at the other end. For example, a type-1 and a type-2 feature give $$3 \times 5 = 15$$ products, which is exactly $$3 + 5 + 7$$, i.e., degrees 1, 2, and 3.

To compute the split, we again look for a change of basis. If we rotate both features, the products transform by a matrix that depends only on the rotation.

$$\bigl(D^{(\ell_1)}\mathbf{x}^{(\ell_1)}\bigr)\otimes\bigl(D^{(\ell_2)}\mathbf{y}^{(\ell_2)}\bigr) = \note{purple}{\bigl(D^{(\ell_1)}\otimes D^{(\ell_2)}\bigr)}{a new representation}\bigl(\mathbf{x}^{(\ell_1)}\otimes\mathbf{y}^{(\ell_2)}\bigr)$$

Here, we omit the argument $$R$$, and $$D^{(\ell_1)}\otimes D^{(\ell_2)}$$ is the Kronecker product of the two matrices. On the circle, one matrix $$P$$ made the representation block diagonal for every angle. Likewise, there is one orthogonal matrix $$\mathbf{C}$$, independent of the rotation, such that

$$\mathbf{C}\,\bigl(D^{(\ell_1)}\otimes D^{(\ell_2)}\bigr)\,\mathbf{C}^\top = D^{(\lvert\ell_1-\ell_2\rvert)}\oplus\cdots\oplus D^{(\ell_1+\ell_2)}.$$

The following figure shows both sides for two vectors, where $$\mathbf{C}$$ is a $$9\times 9$$ matrix.

{% include animation.liquid loading="lazy" path="assets/img/blog/eq_blocks.webp" still="assets/img/blog/eq_blocks-still.webp" alt="Left: a full nine by nine grid of changing purple and amber cells times a column of nine cells equals another column. Right: a grid with nonzero cells only inside three diagonal blocks of size one, three, and five, times a column split into the same groups. The first cell of the column stays the same during the turn." caption="What a rotation \(R\) does to the nine products. Left: in the original order, any entry of the matrix can be nonzero, so every product mixes with every other. Right: after the change of basis \(C\), the same rotation has three blocks, one for each degree. Each block acts only on its own part of the column. The degree 0 product never changes. The entries inside the blocks change with \(R\), but the zeros outside never do." %}

On the left, the matrix that rotates the nine products has no visible structure. On the right, we see the three blocks from before. The first is the dot product, which stays the same, followed by the three components of the cross product and the five components of $$S$$. The entries inside the blocks vary with $$R$$, but the zeros outside do not.

We can therefore apply $$\mathbf{C}$$ to the products once and pass the resulting features on to the next layer. This is the Clebsch-Gordan (CG) tensor product, $$\mathbf{x}\otimes_{\text{cg}}\mathbf{y}=\mathbf{C}\,(\mathbf{x}\otimes\mathbf{y})$$. Writing out the matrix multiplication gives one output component at a time.

> **CG tensor product.** The type-$$\ell$$ part of the product of two features is
>
> $$(\mathbf{x}^{(\ell_1)} \otimes_{\text{cg}} \mathbf{y}^{(\ell_2)})^{(\ell)}_m = \sum_{m_1=-\ell_1}^{\ell_1} \sum_{m_2=-\ell_2}^{\ell_2} \note{purple}{C_{(\ell_1, m_1),(\ell_2, m_2)}^{(\ell, m)}}{fixed number} \, x^{(\ell_1)}_{m_1} \, y^{(\ell_2)}_{m_2}$$
>
> for every degree $$\ell$$ from $$\lvert\ell_1 - \ell_2\rvert$$ to $$\ell_1 + \ell_2$$. The entries of $$\mathbf{C}$$ are called the *Clebsch-Gordan coefficients*. They are computed once and never trained.
{: .block-definition }

What does $$\mathbf{C}$$ look like for two vectors? We have already found its rows without writing them down. The sum of the diagonal, the differences between mirrored cells, and the symmetric rest are all sums of the nine products with fixed coefficients. We only need to scale each row to unit length. For example, the outputs of order $$m=0$$ are

$$\begin{aligned}
f^{(0)}_0 &= \tfrac{1}{\sqrt{3}}\,(x_1y_1+x_2y_2+x_3y_3), \\
f^{(1)}_0 &= \tfrac{1}{\sqrt{2}}\,(x_1y_2-x_2y_1), \\
f^{(2)}_0 &= \tfrac{1}{\sqrt{6}}\,(2x_3y_3-x_1y_1-x_2y_2).
\end{aligned}$$

Up to constant factors, the first is the dot product, and the second is the third component of the cross product.[^norm]

In what sense is this a change of basis? As before, we can use the nine outputs as the coefficients of a function on the sphere, which we call $$F$$. Each output is a sum over the products $$x_ay_b$$, so we can also collect the terms of $$F$$ that belong to the same product.

$$\begin{aligned}
F(\hat{\mathbf{r}}) &= \note{purple}{\sum_{\ell,m} f^{(\ell)}_m\,Y_\ell^m(\hat{\mathbf{r}})}{nine harmonics} \\[2.8em]
&= \note{gray}{\sum_{a,b} x_ay_b\,B_{ab}(\hat{\mathbf{r}})}{nine mixed shapes} \\[2.8em]
B_{ab}(\hat{\mathbf{r}}) &= \sum_{\ell,m} C^{(\ell,m)}_{ab}\,Y_\ell^m(\hat{\mathbf{r}})
\end{aligned}$$

Here, $$C^{(\ell,m)}_{ab}$$ is the entry of $$\mathbf{C}$$ in the row of $$f^{(\ell)}_m$$ and the column of $$x_ay_b$$. Both sums give the same function $$F$$, but they build it from different shapes. The products are its coefficients in the basis $$B_{ab}$$, and the outputs are its coefficients in the basis of harmonics. The following figure shows the two bases, the matrix between them, and the function itself.

{% include animation.liquid loading="lazy" path="assets/img/blog/eq_basis.webp" still="assets/img/blog/eq_basis-still.webp" alt="Top: a row of nine products, each below a small shape. Middle: a nine by nine matrix with fixed numbers, a column of nine outputs, a formula for each output, and the spherical harmonic it multiplies, grouped into degrees zero, one, and two. Bottom: a lobed shape equals a ball plus two lobes plus a stretched shape. As the vectors turn, the matrix and the ball stay the same, and the other large shapes turn." caption="The change of basis for two vectors. Top: the nine products \(x_ay_b\) and the shapes \(B_{ab}\) they multiply. Middle: each row of \(C\) gives one output, written out on the right next to its harmonic \(Y_\ell^m\). Empty cells are zero. Bottom: the function \(F\) and its parts of degree 0, 1, and 2. The distance from the center is the size of the function in that direction. When \(\mathbf{x}\) and \(\mathbf{y}\) turn, the products change, but \(C\) and the small shapes do not." %}

Let us first read a row of the matrix. The first row has the entry $$1/\sqrt{3}\approx 0.58$$ in the columns of $$x_1y_1$$, $$x_2y_2$$, and $$x_3y_3$$, which gives the formula for $$f^{(0)}_0$$ on its right. The next three rows are the components of the cross product. They appear in the order 2, 3, 1 because the harmonics of degree 1 are ordered as $$(y,z,x)$$.

A column tells us what a mixed shape is made of. For example, the first column has three nonzero entries, so

$$B_{11} \approx 0.58\,Y_0^0 - 0.41\,Y_2^0 + 0.71\,Y_2^2.$$

This is the shape above $$x_1y_1$$, with two lobes along the first axis. It contains degrees 0 and 2, so the product $$x_1y_1$$ alone does not belong to a single degree. This is why we could not read off the types from the original nine products.

The bottom row shows $$F$$ on the left, before we split it by degree. When we rotate $$\mathbf{x}$$ and $$\mathbf{y}$$, the outputs of each degree are multiplied by their own $$D^{(\ell)}(R)$$, so $$F$$ rotates without changing its shape. After the change of basis, we can see how each degree contributes. The ball stays the same, whereas the two lobes and the stretch rotate with the vectors. Since the three parts never mix, a network can multiply each of them by its own weight without breaking equivariance. We will use this in the message.

---

## The Equivariant Layer

Let us now come back to the GNN layer in the introduction. We wanted to choose the message function $$\phi$$ and the update function $$\psi$$ such that both are equivariant. We now have all the parts, so let us go through the message, the sum, and the update in turn.

### The Message

The message from atom $$j$$ to atom $$i$$ depends on the feature of atom $$j$$ and the relative displacement $$\mathbf{r}_{ij}$$. What types do these inputs have?

In the first layer, the feature is an embedding of the atom type, similarly to word embeddings in NLP. Although we refer to this embedding as a *vector*, none of its entries change under rotation. Hence, it consists of multiple channels of type-0 features. We split the displacement into its length $$r_{ij}$$ and its direction $$\hat{\mathbf{r}}_{ij}$$. The length is invariant to rotations, so we can apply an arbitrary neural network to it. The direction gives us a type-$$\ell_f$$ feature $$Y^{(\ell_f)}(\hat{\mathbf{r}}_{ij})$$ for any degree $$\ell_f$$ we like.

We combine the feature of the neighbor and the direction using a CG tensor product. Since we know the type of each output, we can collect the terms of the same type and take a weighted sum, where the weights depend on the distance.

> **Message of a spherical equivariant layer.** The type-$$\ell$$ part of the message from atom $$j$$ to atom $$i$$ is
>
> $$\mathbf{m}_{ij}^{(\ell)} = \sum_{\ell_{\text{in}},\, \ell_f} \note{teal}{W^{(\ell_{\text{in}}, \ell_f, \ell)}(r_{ij})}{distance} \left( \note{purple}{\mathbf{h}_j^{(\ell_{\text{in}})}}{neighbor} \otimes_{\text{cg}} \note{teal}{Y^{(\ell_f)}(\hat{\mathbf{r}}_{ij})}{direction} \right)^{(\ell)}$$
>
> Here, $$W(r_{ij})$$ is a learned function of the distance. With several channels, it is a matrix that mixes them. The sum runs over the pairs with $$\lvert \ell_{\text{in}} - \ell_f \rvert \leq \ell \leq \ell_{\text{in}} + \ell_f$$, and $$\ell_f$$ is called the *filter* degree.
{: .block-definition }

Is this message equivariant? If we rotate the molecule, the distances and hence the weights do not change, and every product is multiplied by the same matrix $$D^{(\ell)}(R)$$. The message is therefore a type-$$\ell$$ feature for any choice of the learnable parameters.

How does the filter degree $$\ell_f$$ affect the message? If we set $$\ell_f$$ to zero, the lower and upper bounds on the output degree coincide, and the output has the same type as the input. Starting from the atom type embeddings, we would only obtain scalars. With a degree-1 filter, we can already construct a vector from a scalar feature and the edge direction. The following figure shows which outputs we can reach from each input for the first three filter degrees.

{% include figure.liquid loading="eager" path="assets/img/blog/eq_wiring.svg" alt="Three wiring diagrams between input degrees zero to three on the left and output degrees zero to three on the right. With filter degree zero the lines are horizontal. With filter degrees one and two, each input connects to a wider range of outputs." class="img-fluid rounded" zoomable=true caption="Each line is an allowed product. It goes from the input degree \(\ell_{\text{in}}\) on the left to an output degree \(\ell\) on the right that satisfies the rule at the top, with degree 0 in the first row and degree 3 in the last. Dark lines are the paths into degree 1. (a) A filter of degree 0 carries no direction, and each degree stays where it is. (b) A filter of degree 1 connects neighboring degrees. A scalar can only become a vector. (c) A filter of degree 2 reaches further." %}

As we stack layers with $$\ell_f\geq 1$$, information can move from any degree to any other. For example, the dark lines in (b) show that a type-1 output can collect information from inputs of types 0, 1, and 2.

### The Sum over Neighbors

As in the introduction, atom $$i$$ sums the messages from its neighbors, separately for each degree. Every message is multiplied by the same $$D^{(\ell)}(R)$$, so the sum $$\mathbf{m}_i^{(\ell)}$$ is again a type-$$\ell$$ feature. But how much can the atom still tell about its neighbors after adding everything up?

Consider the first layer, and suppose all the neighbors have the same scalar feature. Let us ignore the distances and set the weights such that atom $$i$$ receives the following message for each degree.

$$\mathbf{m}_i^{(\ell)} = \sum_{j \in \mathcal{N}(i)} Y^{(\ell)}(\hat{\mathbf{r}}_{ij})$$

As before, we can picture this feature as a function on the sphere, $$\sum_{\ell} \mathbf{m}_i^{(\ell)} \cdot Y^{(\ell)}(\hat{\mathbf{r}})$$. Which function is it? As in a Fourier series, we obtain the coefficients of a function by multiplying it with each basis function and integrating. For a sharp spike at $$\hat{\mathbf{r}}_{ij}$$, the integral picks the value at the spike, i.e., $$Y^{(\ell)}(\hat{\mathbf{r}}_{ij})$$. The message therefore describes a sum of spikes, one pointing at each neighbor, and the maximum degree $$L$$ decides how sharply we can draw them. The following figure shows this function for three neighbors and three values of $$L$$.

{% include animation.liquid loading="lazy" path="assets/img/blog/eq_neighbors.webp" still="assets/img/blog/eq_neighbors-still.webp" alt="Three panels with the same three teal neighbors turning around a center. With degrees up to one the central shape is a rounded blob. With degrees up to two it is elongated. With degrees up to four it has one clear lobe pointing at each neighbor. Below each shape, bars show the four, nine, or twenty-five numbers that describe it." caption="What atom \(i\), at the center, receives from its neighbors \(j = 1, 2, 3\) (teal) in the first layer. The distance from the center is the size of the pattern in that direction, scaled separately in each panel, and amber marks negative values. With degrees up to 1, the atom knows only the average direction. With degrees up to 4, it can tell the three neighbors apart." %}

The bars are the individual coefficients. When we rotate the neighbors by $$R$$, each group of bars is multiplied by $$D^{(\ell)}(R)$$, and the shape rotates by $$R$$. With degrees 0 and 1, the atom only knows the number of neighbors and the sum of their directions, up to constant factors. Many different configurations give the same sum. As we increase $$L$$ to 4, we can distinguish the three individual directions.

How does this help us predict a scalar quantity such as the energy? A linear layer cannot turn a higher-degree feature into a scalar, but a product can. For example, the squared norm $$\lVert\mathbf{m}_i^{(\ell)}\rVert^2$$ is invariant to rotations. If we expand the square, we obtain one term for each pair of neighbors $$j$$ and $$k$$, which depends only on the angle $$\theta_{jk}$$ between them. For $$\ell = 1$$, the term is proportional to $$\cos\theta_{jk}$$, and for $$\ell = 2$$, to $$3\cos^2\theta_{jk} - 1$$. Hence, each additional degree provides the scalar features with a new measurement of the bond angles.

### The Node Update

It remains to choose the update function $$\psi$$. In a standard GNN, this is where we would apply an activation function. Consider applying ReLU to a vector $$(1,0,0)$$. If we first apply ReLU and then rotate the vector by 180 degrees around the $$z$$-axis, we obtain $$(-1,0,0)$$. If we reverse the order of these two operations, we obtain the zero vector. Hence, applying ReLU to the components of a type-1 feature breaks equivariance. The same issue arises for higher degrees.

Do we need an activation function at all, given that the message already contains a product? One of its two inputs, $$Y^{(\ell_f)}(\hat{\mathbf{r}}_{ij})$$, is independent of the node features. For fixed atomic positions, the message is thus still linear in $$\mathbf{h}_j$$, and we need a nonlinearity somewhere else.

For type-0 features, we can use any standard activation function. For a higher-degree feature, a commonly used approach is to multiply the entire feature by a scalar $$\sigma(s)$$, where $$\sigma$$ is an activation function such as sigmoid or SiLU and $$s$$ does not change under rotation. This is called a *gated nonlinearity*. For example, $$s$$ can be a type-0 feature produced by the same layer or the norm of the feature itself. Since the gate is unchanged by a rotation, we can apply it before or after rotating the feature.

The update combines the previous feature of the atom with the summed message. Both have type $$\ell$$, so we can mix their channels linearly and then apply the gate.

$$\mathbf{h}_i'^{(\ell)} = \note{amber}{\sigma\bigl(s_i^{(\ell)}\bigr)}{gate}\,\bigl(\note{gray}{\mathbf{h}_i^{(\ell)} A^{(\ell)}}{previous feature} + \note{indigo}{\mathbf{m}_i^{(\ell)} B^{(\ell)}}{message}\bigr)$$

Here, $$A^{(\ell)}$$ and $$B^{(\ell)}$$ are learned matrices acting on the channels, i.e., the columns of the feature, and $$s_i^{(\ell)}$$ is a scalar feature. This completes the layer. The following figure puts the message, the sum, and the update together.

{% include figure.liquid loading="lazy" path="assets/img/blog/eq_layer.svg" alt="Diagram of one layer. Brackets mark three equations. The neighbor feature, the direction encoded by spherical harmonics, and a function of the distance enter a product that forms the message. Messages are summed over neighbors. The sum and the atom's own feature enter an update with a linear map and a gate." class="img-fluid rounded bg-white" zoomable=true caption="One spherical equivariant layer, with the three equations above the boxes that compute them. In the message, the neighbor's feature \(\mathbf{h}_j\) meets the geometry of the edge \(\mathbf{r}_{ij}\) in a product \(\otimes_{\mathrm{cg}}\). The direction of the edge enters through spherical harmonics \(Y^{(\ell_f)}\), and its length through a learned function \(W\). After summing over neighbors, we combine the sum with the atom's own feature \(\mathbf{h}_i\) using an equivariant linear map and a gate." %}

Reading from left to right, the feature of the neighbor meets the direction and the length of the edge, the messages are summed, and the result is combined with the atom's own feature. Every arrow carries features whose types we know, whatever the learned weights are. A network repeats this layer several times.

### The Output

How do we turn the features of the last layer into a prediction? For an invariant quantity such as the energy, we use the type-0 features and sum over the atoms. For the forces, we can either read out the type-1 features directly or compute the negative gradient of the predicted energy, $$\mathbf{F}_i = -\nabla_{\mathbf{r}_i} E$$.

Does the gradient of an invariant energy rotate as a force should? Moving an atom by $$R\,\mathbf{d}$$ in the rotated molecule changes the energy by the same amount as moving it by $$\mathbf{d}$$ in the original one. Hence, the direction in which the energy decreases fastest rotates along with the molecule, i.e., $$\mathbf{F}_i(R\,\mathbf{x}) = R\,\mathbf{F}_i(\mathbf{x})$$. This approach has another advantage. The work done by these forces is exactly the decrease in the predicted energy, so moving the atoms around and back to where they started yields zero net work. Such forces are called *conservative*. In a molecular dynamics simulation, this prevents the molecule from steadily gaining or losing energy because of the model. The price is that we need to backpropagate through the energy prediction.

### Making the Message Fast

We saw that a larger $$L$$ allows an atom to tell its neighbors apart more sharply. How expensive is it? There are on the order of $$L^3$$ valid combinations of the degrees $$\ell_{\text{in}}$$, $$\ell_f$$, and $$\ell$$ in the message. For each combination, a dense array of CG coefficients contains $$O(L^3)$$ entries, one for each combination of the three orders. Hence, a naive implementation takes $$O(L^6)$$ operations for a fixed number of channels. eSCN ([Passaro & Zitnick, 2023](#ref-passaro2023)) reduces this to $$O(L^3)$$ by using the fact that one of the two inputs comes from a *single* direction.

Since the message is equivariant, we are free to rotate the inputs, compute the message, and rotate the output back. Which coordinate system would simplify the computation? For each edge, we can choose a rotation $$R$$ that aligns the edge with the $$z$$-axis. Recall that a harmonic of order $$m \neq 0$$ oscillates as we walk around the $$z$$-axis. On the axis itself, there is nowhere to walk, so its value has to be zero. The following figure shows the values $$Y_\ell^m(R\,\hat{\mathbf{r}}_{ij})$$ as we turn the edge.

{% include animation.liquid loading="lazy" path="assets/img/blog/eq_align.webp" still="assets/img/blog/eq_align-still.webp" alt="Left: an arrow from atom i to atom j turns until it lies on the vertical z axis. Right: sixteen bars for the harmonics of degrees zero to three. As the arrow reaches the axis, all bars shrink to zero except the middle bar of each degree." caption="Turning the edge from atom \(i\) to atom \(j\) onto the \(z\) axis. Each bar is one number \(Y_\ell^m(R\,\hat{\mathbf{r}}_{ij})\). When the edge lies on the axis, only the bar with \(m = 0\) survives in each degree." %}

Once the edge lies on the axis, only one bar with $$m=0$$ is left in each degree. We can now use this to simplify the product in two ways.

First, we can still rotate the coordinate system around the edge without changing its direction. Such a rotation leaves the edge feature unchanged, so it acts only on the other input and on the output. As we saw earlier, a rotation around the $$z$$-axis acts independently on each frequency. An output of order $$m$$ can therefore only depend on inputs of orders $$m$$ and $$-m$$.

Second, each filter degree $$\ell_f$$ now contributes only one fixed number, its $$m=0$$ entry. For a given input degree, output degree, and order, all the filter degrees multiply the same pair of input components, and we can replace their weighted sum by a single pair of learned weights.[^escnweights] eSCN learns these weights directly, so it needs neither the CG coefficients nor the sum over $$\ell_f$$.

For each order, mixing the input and output degrees now takes $$O(L^2)$$ operations. Summing over $$O(L)$$ orders gives $$O(L^3)$$ operations. Rotating the features to the edge-aligned coordinate system and back also takes $$O(L^3)$$ operations, since we apply a separate $$D^{(\ell)}(R)$$ for each degree.

---

## Modern Architectures

Existing architectures differ mainly in which operations of the above layer they modify.

- **Tensor Field Networks** (<span id="cite-thomas2018"></span>[Thomas et al., 2018](#ref-thomas2018)) use type-$$\ell$$ node features and combine them with spherical harmonics and learnable radial functions on the edges using CG tensor products.
- **NequIP** (<span id="cite-batzner2022"></span>[Batzner et al., 2022](#ref-batzner2022)) used equivariant message passing for interatomic potentials, with energies as invariant outputs and forces obtained from the energy gradient. Its main contribution was showing that rotational equivariance improves data efficiency for molecular force fields.
- **MACE** (<span id="cite-batatia2022"></span>[Batatia et al., 2022](#ref-batatia2022)) takes CG tensor products of the aggregated messages. To see why this is useful, consider multiplying two sums over neighbors. Expanding the product, we obtain terms involving two different neighbors and the central atom, allowing us to model many-body interactions within a single layer.
- **Equiformer** (<span id="cite-liao2023"></span>[Liao & Smidt, 2023](#ref-liao2023)) combined type-$$\ell$$ features with transformer-style attention. The attention weights decide how strongly neighboring atoms interact, while the feature updates still respect the rotation law.
- **eSCN** (<span id="cite-passaro2023"></span>[Passaro & Zitnick, 2023](#ref-passaro2023)) exploits the freedom to choose a coordinate system for each edge. As we just saw, this allows us to replace the $$SO(3)$$ convolution with a more efficient $$SO(2)$$ computation and use higher-degree features.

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

[^indexing]: A subscript on a vector symbol denotes its component, e.g., $$x^{(\ell)}_m$$ is the $$m$$-th component of $$\mathbf{x}^{(\ell)}$$.

[^sphericaltensor]: The term "spherical tensor" comes from physics, where it refers to a set of quantities that transform under rotations according to a Wigner-D matrix of a specific degree. In the equivariant neural network literature, type-$$\ell$$ features are also called "steerable features" because we can predict, or "steer," exactly how they change under any rotation.

[^laplacian]: In general, the degree-$$\ell$$ spherical harmonics are the polynomials in $$x,y,z$$ whose terms all have degree $$\ell$$ and whose Laplacian $$\partial_x^2 + \partial_y^2 + \partial_z^2$$ is zero, restricted to the unit sphere. The Laplacian does not depend on the choice of axes, so a rotation preserves both properties. For degree 2, the Laplacian is zero for $$xy$$, $$x^2-y^2$$, and $$2z^2-x^2-y^2$$, which equals $$3z^2-1$$ on the sphere, but not for $$x^2+y^2+z^2$$. This is why the constant separates from the other five.

[^physicsh]: From a physics standpoint, spherical harmonics are the eigenstates of angular momentum operators acting on the function space of the sphere. Angular momentum operators describe infinitesimal rotations, which is why the transformation of spherical harmonics under finite rotations is so well-behaved.

[^norm]: With an orthogonal $$\mathbf{C}$$, the two outputs are $$\mathbf{x} \cdot \mathbf{y} / \sqrt{3}$$ and $$\mathbf{x} \times \mathbf{y} / \sqrt{2}$$. Each block is fixed only up to a sign, and libraries also differ in how they normalize the blocks. Because a learned weight multiplies every block, these choices do not change what the network can express.
[^escnweights]: There are two weights because a linear map of the pair $$(m, -m)$$ that commutes with rotations around the edge is itself a rotation combined with a scaling, and this has two free parameters. For $$m = 0$$, one weight suffices.
