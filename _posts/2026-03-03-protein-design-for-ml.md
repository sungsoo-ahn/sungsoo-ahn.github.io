---
layout: post
title: "Protein Design"
date: 2026-03-03
last_updated: 2026-12-31
description: "What did the designers of LCB1 get right? A guide to protein folding, binding, and the geometry of comparing two structures."
post_type: tutorial
authors: ["Sungsoo Ahn"]
order: 1
series: ml-for-science
series_title: "ML for Science Foundations"
series_description: "A guided route through scientific ML topics: quantum chemistry, equivariant molecular models, electrocatalysis, and protein design."
series_order: 4
categories: [protein-science]
tags: [protein-design, structural-biology, machine-learning, generative-models]
toc:
  sidebar: left
related_posts: false
---

<p style="color: #666; font-size: 0.9em; margin-bottom: 1.5em;">
<em>Note: This introduction is for readers familiar with machine learning who are new to protein structure. The views of LCB1 all come from the same <a href="https://www.rcsb.org/structure/7JZU">experimental structure</a>.</em>
</p>

## Introduction

<span id="cite-cao2020"></span>[Cao et al. (2020)](#ref-cao2020) reported the design of a small protein called LCB1 that binds to the spike protein of SARS-CoV-2. The virus enters our cells by attaching a part of the spike protein, called the receptor-binding domain, to a protein on the cell surface called ACE2. LCB1 was designed to occupy this part of the spike protein first and thereby block the virus. One of the results I would like to discuss in this post is the comparison between the computationally designed structure of the complex and the structure determined by cryo-electron microscopy (cryo-EM). The authors reported a deviation of **1.27 Å** between the two structures, where 1 Å is 0.1 nm.

What exactly does it mean for two protein structures to differ by 1.27 Å? To see why this question is somewhat subtle, consider the following example, where we move LCB1 (purple) relative to its binding partner without changing the structure of LCB1 itself.

{% include animation.liquid path="assets/img/blog/pd_interface.webp" still="assets/img/blog/pd_interface-still.webp" alt="A designed three-helix binder lifts off its target surface, reveals the contact patch, and returns." caption="The animation lifts and turns LCB1 (purple) to reveal where it touches the receptor-binding domain of the spike protein (pale lavender). Rose marks the contact region. Only the bound pose comes from the cryo-EM structure (PDB 7JZU)." %}

For simplicity, let us first consider a translation without any rotation. To compare two structures, we first *align* them, i.e., rotate and translate one of them as a rigid body so that it overlaps with the other as closely as possible. If we align the two structures of LCB1 before comparing them, the distance is zero. On the other hand, if we align the binding partners, the distance is exactly the magnitude of the translation. In the former case, we are asking whether LCB1 folds into the intended structure. In the latter case, we are additionally asking whether it binds in the intended position relative to the other protein.

For LCB1, the second question matters, since the protein has to cover the right part of the spike protein to block the virus. Finding a protein that performs such a function is called *protein design*, and from an ML perspective, it is a conditional generative modeling problem. Given a desired function, e.g., binding to a particular site of a protein, we would like to generate a sequence of discrete tokens corresponding to amino acids. One interesting aspect of this problem is that the function depends on the three-dimensional structure adopted by the sequence.

In this post, I will introduce some basic concepts in structural biology using LCB1 as a running example. In particular, we will discuss the relationship between the **sequence, structure, and function** of a protein and how the problems studied in the ML literature are related to these three quantities. We will then come back to the question of what the 1.27 Å reported in the paper measures.

## From sequence to structure

Let us start with what a protein is made of. A protein consists of one or more chains of amino acids. We refer to each amino acid incorporated into a chain as a *residue*. The residues share a common set of backbone atoms and differ in the side chain attached to the alpha carbon (Cα). Hence, specifying the sequence of amino acids amounts to specifying which side chain is attached at each position.

{% include figure.liquid loading="eager" path="assets/img/blog/pd_side_chains.png" alt="Ball-and-stick models of the twenty amino acids in three rows: hydrophobic, polar, and charged." class="img-fluid rounded mx-auto d-block" zoomable=true caption="The 20 standard amino acids. The pale atoms at the bottom belong to the backbone. Nitrogen is blue, oxygen red, and sulfur yellow. Hydrogen atoms are omitted, so glycine appears to have no side chain. Coordinates from PDB 1IGT." %}

For instance, glycine (G) has just a hydrogen atom for a side chain. Tryptophan (W) has two fused rings. Replacing one letter with another can therefore make quite a difference to how much space the chain occupies, even if we leave all the backbone coordinates alone. The rows of the figure show another difference. *Hydrophobic* side chains interact only weakly with water, whereas polar and charged side chains interact strongly. As we will see below, this largely determines which side chains end up inside the protein.

The backbone, in contrast, has the same atoms at every position, so it can form regular patterns. In the first figure, the ribbon represents the backbone of LCB1. Notice that the same local structure, a helix, appears three times along a single chain. What holds the chain in this shape?

{% include figure.liquid loading="eager" path="assets/img/blog/pd_helix_sheet.png" alt="An alpha helix and two beta strands with backbone atoms inside transparent ribbons and dashed hydrogen bonds." class="img-fluid rounded mx-auto d-block" zoomable=true caption="Backbone hydrogen bonds (dashed) run along a helix and across the strands of a sheet. They connect a nitrogen (blue) to an oxygen (red). The hydrogen between them is not drawn. Both examples come from protein G (PDB 1PGB)." %}

The answer is the *hydrogen bond*, a weak attraction between a hydrogen attached to a nitrogen or oxygen atom and another nitrogen or oxygen atom nearby. In an **alpha helix**, a backbone oxygen forms a hydrogen bond with an N–H group four residues farther along the chain. The pattern repeats as we move down the sequence. In a **beta sheet**, the same groups form hydrogen bonds across neighboring strands. Two stretches of chain can lie side by side in a sheet even if they are far apart in the sequence.

These local structures are called *secondary structures*. Suppose that we are given the information that LCB1 consists of three helices. Can we reconstruct the three-dimensional structure of LCB1? We still need to know how the three helices are arranged relative to each other. This arrangement is part of the *tertiary structure* of the protein. For a protein consisting of multiple chains, such as hemoglobin, we need to consider one more level of organization.

{% include figure.liquid loading="eager" path="assets/img/blog/pd_levels.png" alt="Hemoglobin at four levels: a sequence of letters, one helix, one folded chain, and four chains together." class="img-fluid rounded mx-auto d-block" zoomable=true caption="Four levels of structure in hemoglobin (PDB 4HHB). Follow the purple letters into a helix, the helix into a folded chain, and the chain into the four-chain assembly. The sequence is the primary structure and the arrangement of chains is the quaternary structure. Heme groups are omitted." %}

Even if we correctly predict the structure of each of the four chains of hemoglobin, we still need to predict their relative positions and orientations. This is precisely the distinction we made in the introduction when comparing two structures of a protein complex.

So far, the two structures we compared belonged to the same protein. When do we say that two proteins with different sequences have the same structure? We usually ask whether they share a *fold*, i.e., whether their elements of secondary structure are arranged and connected in the same way. Interestingly, proteins with very different sequences can share a fold. For a long chain, we can ask this question separately for each *domain*, a compact region that often folds largely independently. The receptor-binding domain of the spike protein is one example.

### Evolution and MSAs

If very different sequences can share a fold, which positions of a sequence matter for it? Evolution has left us many examples to compare. Related proteins across species, called homologs, share a common ancestor. Lining up homologous sequences produces a multiple sequence alignment (MSA), which reveals conservation: positions that remain fixed across millions of years of evolution can indicate a structural or functional constraint.

{% include figure.liquid loading="eager" path="assets/img/blog/illustrations/pd_alignment.svg" alt="Four illustrative sequences share several columns. Two rows have a gap in the fifth column." class="img-fluid rounded mx-auto d-block" width="100%" zoomable=true caption="Read down a column to compare corresponding positions. Purple marks letters shared by all four sequences, while a dash keeps neighboring positions aligned. The short sequences are invented to illustrate conservation and gaps. <a href='/assets/img/blog/pd_msa_source.gif'>Original alignment</a>." %}

What about the positions that do change? Suppose that two residues touch each other in the folded structure. If a mutation makes one of the side chains larger, the protein may only remain stable if the other becomes smaller. Over many related sequences, we would observe the two positions changing together, even if they are far apart along the chain. This is called *coevolution*. In the above figure, the third and the last columns show such a pattern: V always appears with E, and L always appears with D.

Conversely, when two positions are statistically coupled, we can take this as evidence that they are in contact. The evidence is not conclusive, since two positions can also be coupled through a third one or simply because the sequences inherited both letters from the same ancestor. Nevertheless, this was the key insight behind early contact prediction methods and a core input to AlphaFold2. For ML researchers, MSAs are the protein equivalent of a large unlabeled dataset: they encode structural constraints without explicit 3D labels. Note that LCB1 was designed rather than evolved, so it has no such family of related sequences. We will come back to this point when we discuss structure prediction.

## What determines the stability of a protein?

So far, we have discussed how the three-dimensional structure of a protein constrains its amino acid sequence. Conversely, given a sequence, why would the protein adopt a particular structure? The hydrogen bonds along the backbone explain each helix of LCB1, but not why the three helices stay together. In the ribbon representation, there even seems to be a considerable amount of empty space between the three helices. Let us visualize some of the side chains using their approximate atomic sizes.

{% include animation.liquid path="assets/img/blog/pd_core.webp" still="assets/img/blog/pd_core-still.webp" alt="A small three-helix protein turns once, showing amber hydrophobic side chains packed between its helices." caption="LCB1 viewed on its own. Hydrophobic side chains (amber) fill the gaps between helices. A few remain visible on the surface. The coordinates come from the bound structure (PDB 7JZU)." %}

Many of the amber groups are mostly carbon and hydrogen. Water molecules next to these nonpolar surfaces have fewer ways to arrange themselves while maintaining their hydrogen bonds. When the groups pack together, less nonpolar surface is exposed to water. This *hydrophobic effect* helps explain why soluble proteins often have a densely packed, nonpolar interior.

Other interactions add to this effect. We have already met the hydrogen bonds along the backbone. A *salt bridge* is the attraction between a positively and a negatively charged side chain. A *disulfide bond* is a covalent bond between two cysteines, which ties distant parts of the chain together. At close range, weak van der Waals attractions add up over the many atoms of a packed core.

Can we then fill the core with arbitrary hydrophobic side chains? Overlapping atoms repel one another strongly, so the side chains have to fit together like pieces of a puzzle. Moreover, each piece comes in only a few shapes. A side chain can rotate about several bonds, but only a few arrangements, called *rotamers*, occur frequently. The backbone is restricted as well, and a *Ramachandran plot* shows which combinations of two backbone angles occur in known structures.

Once the side chains fit together, all of these interactions favor the folded structure. However, there are many more possible conformations of an unfolded chain than those of a tightly packed structure. To illustrate why this matters, suppose there are a million unfolded conformations and a single folded conformation. Even if the folded conformation is ten times as likely as each individual unfolded conformation, the probability of observing the folded protein is approximately one in a hundred thousand.

How can a protein fold at all? The folded conformation has to be more than a million times as likely as each individual unfolded conformation. This is where the interactions discussed above come in. At temperature $$T$$, the probability of a conformation $$x$$ with energy $$E(x)$$ is proportional to $$e^{-E(x)/k_BT}$$, where $$k_B$$ is the Boltzmann constant and $$E(x)$$ includes the average effect of the surrounding water.[^boltzmann] The energies of the individual interactions add up, so the corresponding factors multiply. For example, suppose that the folded conformation has twenty favorable contacts, each of which increases its probability by a factor of only 2.5. Together, they give a factor of $$2.5^{20} \approx 9 \times 10^7$$, and the protein is folded about 99% of the time.

In both examples, we compared the *sum* of the probabilities of all the conformations belonging to each state. The **free energy** of a state $$S$$ expresses this sum on the scale of an energy.

$$
F_S = -k_BT \log \note{gray}{\sum_{x \in S}}{all conformations of the state} \note{purple}{e^{-E(x)/k_BT}}{weight of each one}
$$

The state with the lower free energy has the higher probability at equilibrium. In our example, if we set the energy of an unfolded conformation to zero, the million unfolded conformations give $$-k_BT\log 10^6 \approx -13.8\,k_BT$$, whereas the single folded conformation reaches $$-k_BT\log 2.5^{20} \approx -18.3\,k_BT$$. With a factor of only ten, as in the first example, the unfolded state would win.

The same counting explains the hydrophobic effect. Folding reduces the number of arrangements of the chain, but it also releases the water molecules next to the nonpolar surfaces, which increases the number of arrangements of the water. This is part of the average effect of the water that we included in $$E(x)$$.

The following animation illustrates this competition between the unfolded and the folded state. The height is the energy $$E(x)$$ of a single conformation, and the width at a given height represents how many conformations have this energy. The unfolded state has the advantage in width and the folded state has the advantage in depth.

{% include animation.liquid path="assets/img/blog/pd_funnel.webp" still="assets/img/blog/pd_funnel-still.webp" alt="Beads roll from the bumpy rim of a funnel into the narrow well at its bottom." caption="A schematic energy landscape. Each bead represents a copy of the chain, nearby points represent similar shapes, and height is the energy of that shape, including the average effect of the water. The rim holds many shapes of high energy and the well holds a few similar shapes of low energy. Here, the well is deep enough to win. Several paths lead to it. This is a toy landscape, not computed for LCB1." %}

Note that even the bottom of the energy landscape has a finite width. In particular, a folded protein fluctuates among many similar conformations. When we represent LCB1 by a single set of atomic coordinates, we ignore these fluctuations as well as the surrounding water molecules.

### Stability and aggregation

How can we measure the stability of a protein in an experiment? As we increase the temperature, the advantage of the folded state in energy matters less, and the protein eventually unfolds. The *melting temperature* $$T_m$$ is the temperature at which half of the proteins are folded. For most of the optimized designs in the LCB1 paper, it was above 90 °C.

A stable structure is not sufficient, however. So far, we have considered a single chain, while a test tube contains many of them, and separate chains can stick together. A protein can have a stable folded state and still form aggregates. This often happens when hydrophobic patches, which would be buried in a core, are exposed on the surface.

This looks like a problem for LCB1, since some of the side chains highlighted in amber appear to be exposed to water. Recall, however, that we have visualized only LCB1 in the above figure. What happens to these side chains when we consider the entire complex?

## From structure to function

Many proteins carry out their functions by binding to other molecules. In the case of LCB1, part of the surface that appeared to be exposed in the previous figure is actually in contact with the other protein. We call this region the **binding interface**. Several of the interactions that stabilize the structure of an individual protein also occur at the interface between two proteins.

{% include figure.liquid loading="eager" path="assets/img/blog/pd_contacts.png" alt="Close-ups of hydrophobic packing, a hydrogen bond, a salt bridge, and a disulfide bond in real proteins." class="img-fluid rounded mx-auto d-block" zoomable=true caption="Packing inside LCB1 and a salt bridge across its interface (PDB 7JZU), a hydrogen bond in protein G (1PGB), and a covalent disulfide bond in an antibody (1IGT). Nitrogen is blue, oxygen red, and sulfur yellow." %}

For example, the two oppositely charged groups in the salt bridge belong to different proteins. The dashed hydrogen bond in the neighboring panel joins two parts of the same protein. Hence, what we learned about folding carries over to binding. The atoms obey the same physics, and the only difference is whether the two groups belong to the same chain.

How much of a protein takes part in binding? Antibodies, the proteins our immune system uses to recognize a virus, illustrate how small this part can be. A typical antibody of the kind shown below has four chains. Much of the variation that lets different antibodies recognize different molecules occurs in short loops at the tips of its arms.

{% include figure.liquid loading="eager" path="assets/img/blog/pd_antibody.png" alt="A complete antibody with two heavy chains, two light chains, and binding loops at the ends of its two arms." class="img-fluid rounded mx-auto d-block" zoomable=true caption="A mouse antibody (PDB 1IGT) has two heavy chains (purple) and two light chains (pale). The loops in rose form much of the binding surface at each tip." %}

Different antibodies can also bind to different sites of the same target protein. The site is called the *epitope*, and the matching surface of the antibody is called the *paratope*. The choice of the site matters for the function. A protein that binds tightly to a remote part of the spike protein may leave the site used by ACE2 open, whereas LCB1 has to cover this site.

Can we infer how strongly two proteins bind simply by looking at the structure of the complex? Recall that to discuss the stability of a folded protein, we also had to consider the unfolded state. Similarly, we need to consider the unbound state, where water molecules can occupy the interface, side chains can rearrange, and the two proteins can translate and rotate independently.

### Affinity, specificity and function

To quantify how strongly two proteins bind, we can compare the bound and unbound states in the same way as the folded and unfolded states. One difference is that two molecules meet more often when there are more of them, so the answer depends on their concentrations. For a simple reversible association $$A+B\rightleftharpoons AB$$, the equilibrium dissociation constant is

$$
K_d=\frac{\noteup{gray}{[A][B]}{unbound}}{\note{rose}{[AB]}{bound}}.
$$

Brackets denote equilibrium concentrations of the indicated species. When the free concentration of B equals $$K_d$$, the concentrations of A and AB are equal. Half the A molecules are bound. A smaller $$K_d$$ means tighter binding under these conditions. For LCB1, the authors reported a $$K_d$$ below 1 nM, which was too strong to measure reliably with their instrument. In other words, a free concentration of 1 nM is already sufficient to occupy more than half of the binding sites. We would also like the protein not to bind to anything else. *Specificity* asks how the affinity compares across different partners.

For LCB1, blocking the site is the function, so tight and specific binding is what we need. For other proteins, binding is only the first step. An enzyme has to speed up a chemical reaction of the molecule it binds, which depends on the free energy barrier along the reaction rather than on $$K_d$$. In other proteins, binding at one site shifts the protein toward a different structure and thereby changes its behavior at a distant site, a phenomenon called *allostery*.

## Machine learning problems in protein design

We have discussed how the sequence of a protein is related to its structure and how the structure is related to its function. In protein design, we are typically given a desired function, while both the sequence and the structure are unknown. For example, the three-helix structure of LCB1 was itself part of the design.

The original work on LCB1 in 2020 used Rosetta-based calculations (<span id="cite-leman2020"></span>[Leman et al., 2020](#ref-leman2020)) and experimental screening. Rosetta considers the energy of different sequences and side-chain conformations using interactions such as those discussed above. The following ML models were developed after this work. One way of understanding the differences among these models is to consider which of the three quantities are given as inputs and which are predicted.

**From sequence to structure.** Given an amino acid sequence, we would like to predict the three-dimensional structure of the protein. This is the structure prediction problem studied by AlphaFold2 (<span id="cite-jumper2021"></span>[Jumper et al., 2021](#ref-jumper2021)), which also utilizes a multiple sequence alignment of related proteins. For a designed protein such as LCB1, which has no relatives, it is useful to predict the structure from a single sequence. ESMFold (<span id="cite-lin2023"></span>[Lin et al., 2023](#ref-lin2023)) does this by replacing the alignment with a protein language model. Also, to predict how LCB1 binds to its target, we need the structure of a complex. AlphaFold 3 (<span id="cite-abramson2024"></span>[Abramson et al., 2024](#ref-abramson2024)) and Boltz-1 (<span id="cite-wohlwend2024"></span>[Wohlwend et al., 2024](#ref-wohlwend2024)) predict complexes of proteins with other molecules, including nucleic acids and small molecules.

{% include figure.liquid loading="eager" path="assets/img/blog/illustrations/pd_structure_prediction.svg" alt="A sequence alignment and a matrix of residue relationships inform a three-dimensional chain model." class="img-fluid rounded mx-auto d-block" width="100%" zoomable=true caption="In this simplified view of AlphaFold2, the model updates information about the alignment and about pairs of residues together. The structure module uses these representations to predict coordinates. The highlighted pair shows how distant positions along a chain can be close in space. Based on Jumper et al. (2021). <a href='/assets/img/blog/pd_alphafold_overview_source.jpg'>Architecture and experimental comparisons</a>." %}

**From structure to sequence.** Given a backbone structure, which amino acid sequences are compatible with it? This is the **inverse folding** problem studied by ProteinMPNN (<span id="cite-dauparas2022"></span>[Dauparas et al., 2022](#ref-dauparas2022)). Note that the inverse mapping is generally one-to-many. Hence, predicting a sequence different from the one in the database does not necessarily imply that the predicted sequence is incompatible with the given backbone.

**From function to structure.** In the inverse folding problem, we assumed that the backbone structure was given. What if we are only given constraints associated with a desired function? Generative models such as RFdiffusion (<span id="cite-watson2023"></span>[Watson et al., 2023](#ref-watson2023)) consider a conditional distribution over backbone structures. For LCB1, the input would be the structure of the receptor-binding domain and the site we would like to cover, and the model would propose a backbone positioned on this site.

Combining the three, we can design a protein like LCB1. We generate a backbone on the target site, find a sequence for this backbone, and then predict the structure of this sequence. Does the prediction agree with the backbone we started from? This *self-consistency* check allows us to discard a design before spending an experiment on it. Note that both structures in this comparison can be obtained computationally. This is quite different from the comparison made in the LCB1 paper.

### What does a confidence score measure?

The self-consistency check relies on a predicted structure. How much should we trust the prediction? Structure prediction models typically also output an estimate of their own error, but we need to be careful about which error is being estimated.

For example, consider two domains connected by a flexible linker. A model may predict the structure of each domain with high confidence while being uncertain about their relative orientation. A widely used per-residue confidence score, *pLDDT*, estimates how well the distances from a residue to its neighbors agree with the true structure. Since the neighbors mostly belong to the same domain, the score can be high for both domains.

To understand the relative placement of the domains, we can look at the predicted aligned error (PAE), which estimates the positional error of one residue when the predicted and true structures are aligned on another residue. Aligning on a single residue is possible because it contains several backbone atoms, which determine an orientation as well as a position. This is the same idea as in the introduction, where we aligned one protein and measured how far off the other was. The difference is that the model estimates this error without having access to the true structure. In the above example, we may observe a small PAE within each domain and a large PAE between domains. The pTM and ipTM scores summarize the confidence in the overall arrangement and the interfaces, respectively.

In this example, the model is uncertain about an arrangement that is also flexible in the real protein. In general, however, we need to distinguish the uncertainty of a prediction from the flexibility of the protein. The flexibility can be seen in an experiment. For example, the *B-factor* of an atom in an X-ray crystal structure describes how much its position is smeared out, so a high value can reflect motion or disorder. In contrast, a low pLDDT indicates that the model has low confidence in the predicted local structure.

The confidence scores discussed above are computed by a model. Experimentally, we can ask how stable a protein is, how strongly it binds to another protein, and how closely its structure agrees with the design. We discussed the first two questions in terms of the melting temperature and the dissociation constant, respectively. Let us now return to the third question.

## What the 1.27 Å measures

In the LCB1 paper, one set of coordinates came from the design. The other came from fitting an atomic model to cryo-EM data. In [Figure 4B of the paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC7857403/figure/F4/), the authors first aligned the receptor-binding domains, the pale partners in our animation. They then compared the positions of the corresponding Cα atoms of LCB1.

How do we summarize the differences over all the atoms by a single number? Let $$x_i$$ and $$y_i$$ be the two positions of the $$i$$th such atom after this alignment. For $$n$$ matched atoms, the root mean square deviation is

$$
\mathrm{RMSD} = \sqrt{\frac{1}{n}\sum_{i=1}^n \note{purple}{\lVert x_i-y_i\rVert^2}{squared distance of one atom}}.
$$

For example, suppose that we translate LCB1 by 5 Å while fixing its binding partner. The squared distance between each pair of corresponding atoms is then 25 Å², resulting in an RMSD of 5 Å. If we align the two structures of LCB1 with each other, we remove the translation and obtain an RMSD of zero.

The RMSD of 1.27 Å in the paper was obtained **after aligning the receptor-binding domains**. Hence, the comparison takes into account both the structure of LCB1 and its placement relative to the receptor-binding domain.

Is 1.27 Å small? A bond between two carbon atoms is about 1.5 Å long, and two neighboring Cα atoms along a chain are about 3.8 Å apart. The atoms of LCB1 were therefore typically found within about one bond length of where the designers had placed them, including both the errors in its shape and in its placement. Even if the RMSD were zero, however, the structure alone would not tell us how strongly LCB1 binds. This required the separate measurement of $$K_d$$ discussed above.

## References

- <span id="ref-cao2020"></span>Cao, L., et al. (2020). De novo design of picomolar SARS-CoV-2 miniprotein inhibitors. *Science, 370*(6515), 426-431. [DOI](https://doi.org/10.1126/science.abd9909). <a href="#cite-cao2020" class="reversefootnote" role="doc-backlink">↩</a>
- <span id="ref-leman2020"></span>Leman, J. K., et al. (2020). Macromolecular modeling and design in Rosetta: recent methods and frameworks. *Nature Methods, 17*, 665-680. [DOI](https://doi.org/10.1038/s41592-020-0848-2). <a href="#cite-leman2020" class="reversefootnote" role="doc-backlink">↩</a>
- <span id="ref-jumper2021"></span>Jumper, J., et al. (2021). Highly accurate protein structure prediction with AlphaFold. *Nature, 596*, 583-589. [DOI](https://doi.org/10.1038/s41586-021-03819-2). <a href="#cite-jumper2021" class="reversefootnote" role="doc-backlink">↩</a>
- <span id="ref-dauparas2022"></span>Dauparas, J., et al. (2022). Robust deep learning-based protein sequence design using ProteinMPNN. *Science, 378*(6615), 49-56. [DOI](https://doi.org/10.1126/science.add2187). <a href="#cite-dauparas2022" class="reversefootnote" role="doc-backlink">↩</a>
- <span id="ref-lin2023"></span>Lin, Z., et al. (2023). Evolutionary-scale prediction of atomic-level protein structure with a language model. *Science, 379*(6637), 1123-1130. [DOI](https://doi.org/10.1126/science.ade2574). <a href="#cite-lin2023" class="reversefootnote" role="doc-backlink">↩</a>
- <span id="ref-watson2023"></span>Watson, J. L., et al. (2023). De novo design of protein structure and function with RFdiffusion. *Nature, 620*, 1089-1100. [DOI](https://doi.org/10.1038/s41586-023-06415-8). <a href="#cite-watson2023" class="reversefootnote" role="doc-backlink">↩</a>
- <span id="ref-abramson2024"></span>Abramson, J., et al. (2024). Accurate structure prediction of biomolecular interactions with AlphaFold 3. *Nature, 630*, 493-500. [DOI](https://doi.org/10.1038/s41586-024-07487-w). <a href="#cite-abramson2024" class="reversefootnote" role="doc-backlink">↩</a>
- <span id="ref-wohlwend2024"></span>Wohlwend, J., et al. (2024). Boltz-1: Democratizing Biomolecular Interaction Modeling. [bioRxiv](https://doi.org/10.1101/2024.11.19.624167). <a href="#cite-wohlwend2024" class="reversefootnote" role="doc-backlink">↩</a>

[^boltzmann]: This is the Boltzmann distribution, discussed in the post on [ensembles and thermostats](/blog/2026/ensembles-thermostats-barostats/).
