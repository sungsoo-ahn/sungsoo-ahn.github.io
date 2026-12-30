---
layout: post
title: "Protein Design"
date: 2026-03-03
last_updated: 2026-12-30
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

<span id="cite-cao2020"></span>[Cao et al. (2020)](#ref-cao2020) reported the design of a small protein called LCB1 that binds to the spike protein of SARS-CoV-2. One of the results I would like to discuss in this post is the comparison between the computationally designed structure of the complex and the structure determined by cryo-electron microscopy (cryo-EM). The authors reported a deviation of **1.27 Å** between the two structures, where 1 Å is 0.1 nm.

What exactly does it mean for two protein structures to differ by 1.27 Å? To see why this question is somewhat subtle, consider the following example, where we move LCB1 (purple) relative to its binding partner without changing the structure of LCB1 itself.

{% include animation.liquid path="assets/img/blog/pd_interface.webp" still="assets/img/blog/pd_interface-still.webp" alt="A designed three-helix binder lifts off its target surface, reveals the contact patch, and returns." caption="The animation lifts and turns LCB1 (purple) to reveal where it touches the receptor-binding domain of the spike protein (pale lavender). Rose marks the contact region. Only the bound pose comes from the cryo-EM structure (PDB 7JZU)." %}

For simplicity, let us first consider a translation without any rotation. If we align the two structures of LCB1 before comparing them, the distance is zero. On the other hand, if we align the binding partners, the distance is exactly the magnitude of the translation. In the former case, we are asking whether LCB1 folds into the intended structure. In the latter case, we are additionally asking whether it binds in the intended position relative to the other protein.

From an ML perspective, *protein design* is a conditional generative modeling problem. Given a desired function, e.g., binding to a particular protein, we would like to generate a sequence of discrete tokens corresponding to amino acids. One interesting aspect of this problem is that the function depends on the three-dimensional structure adopted by the sequence.

In this post, I will introduce some basic concepts in structural biology using LCB1 as a running example. In particular, we will discuss the relationship between the **sequence, structure, and function** of a protein and how the problems studied in the ML literature are related to these three quantities. We will then come back to the question of what the 1.27 Å reported in the paper measures.

## From sequence to structure

A protein consists of one or more chains of amino acids. We refer to each amino acid incorporated into a chain as a *residue*. The residues share a common set of backbone atoms and differ in the side chain attached to the alpha carbon (Cα). Hence, specifying the sequence of amino acids amounts to specifying which side chain is attached at each position.

{% include figure.liquid loading="eager" path="assets/img/blog/pd_side_chains.png" alt="Ball-and-stick models of the twenty amino acids in three rows: hydrophobic, polar, and charged." class="img-fluid rounded mx-auto d-block" zoomable=true caption="The 20 standard amino acids. The pale atoms at the bottom belong to the backbone. Nitrogen is blue, oxygen red, and sulfur yellow. Hydrogen atoms are omitted, so glycine appears to have no side chain. Coordinates from PDB 1IGT." %}

For instance, glycine (G) has just a hydrogen atom for a side chain. Tryptophan (W) has two fused rings. Replacing one letter with another can therefore make quite a difference to how much space the chain occupies, even if we leave all the backbone coordinates alone.

In the first figure, the ribbon represents the backbone of LCB1. Notice that the same local structure, a helix, appears three times along a single chain.

{% include figure.liquid loading="eager" path="assets/img/blog/pd_helix_sheet.png" alt="An alpha helix and two beta strands with backbone atoms inside transparent ribbons and dashed hydrogen bonds." class="img-fluid rounded mx-auto d-block" zoomable=true caption="Backbone hydrogen bonds (dashed) run along a helix and across the strands of a sheet. Both examples come from protein G (PDB 1PGB)." %}

In an **alpha helix**, a backbone oxygen forms a hydrogen bond with an N–H group four residues farther along the chain. The pattern repeats as we move down the sequence. In a **beta sheet**, the same groups form hydrogen bonds across neighboring strands. Two stretches of chain can lie side by side in a sheet even if they are far apart in the sequence.

These local structures are called *secondary structures*. Suppose that we are given the information that LCB1 consists of three helices. Can we reconstruct the three-dimensional structure of LCB1? We still need to know how the three helices are arranged relative to each other. This arrangement is part of the *tertiary structure* of the protein. For a protein consisting of multiple chains, such as hemoglobin, we need to consider one more level of organization.

{% include figure.liquid loading="eager" path="assets/img/blog/pd_levels.png" alt="Hemoglobin at four levels: a sequence of letters, one helix, one folded chain, and four chains together." class="img-fluid rounded mx-auto d-block" zoomable=true caption="Four levels of structure in hemoglobin (PDB 4HHB). Follow the purple letters into a helix, the helix into a folded chain, and the chain into the four-chain assembly. The sequence is the primary structure and the arrangement of chains is the quaternary structure. Heme groups are omitted." %}

Even if we correctly predict the structure of each of the four chains of hemoglobin, we still need to predict their relative positions and orientations. This is precisely the distinction we made in the introduction when comparing two structures of a protein complex.

A *fold* describes how the elements of secondary structure are arranged and connected. Proteins with very different sequences can share a fold. A single chain can also contain several *domains*, compact regions that often fold largely independently.

### Evolution and MSAs

If very different sequences can share a fold, which positions of a sequence matter for it? Evolution has left us many examples to compare. Related proteins across species, called homologs, share a common ancestor. Lining up homologous sequences produces a multiple sequence alignment (MSA), which reveals conservation: positions that remain fixed across millions of years of evolution can indicate a structural or functional constraint.

{% include figure.liquid loading="eager" path="assets/img/blog/illustrations/pd_alignment.svg" alt="Four illustrative sequences share several columns. Two rows have a gap in the fifth column." class="img-fluid rounded mx-auto d-block" width="100%" zoomable=true caption="Read down a column to compare corresponding positions. Purple marks letters shared by all four sequences, while a dash keeps neighboring positions aligned. The short sequences are invented to illustrate conservation and gaps. <a href='/assets/img/blog/pd_msa_source.gif'>Original alignment</a>." %}

MSAs also reveal coevolution — positions whose substitutions are statistically coupled. Such couplings can provide evidence of structural contacts, although phylogeny and indirect correlations also contribute. This was the key insight behind early contact prediction methods and a core input to AlphaFold2. For ML researchers, MSAs are the protein equivalent of a large unlabeled dataset: they encode structural constraints without explicit 3D labels.

## What determines the stability of a protein?

So far, we have discussed how the three-dimensional structure of a protein constrains its amino acid sequence. Conversely, given a sequence, why would the protein adopt a particular structure? In the ribbon representation of LCB1, there seems to be a considerable amount of empty space between the three helices. Let us visualize some of the side chains using their approximate atomic sizes.

{% include animation.liquid path="assets/img/blog/pd_core.webp" still="assets/img/blog/pd_core-still.webp" alt="A small three-helix protein turns once, showing amber hydrophobic side chains packed between its helices." caption="LCB1 viewed on its own. Hydrophobic side chains (amber) fill the gaps between helices. A few remain visible on the surface. The coordinates come from the bound structure (PDB 7JZU)." %}

Many of the amber groups are mostly carbon and hydrogen. Water molecules next to these nonpolar surfaces have fewer ways to arrange themselves while maintaining their hydrogen bonds. When the groups pack together, less nonpolar surface is exposed to water. This *hydrophobic effect* helps explain why soluble proteins often have a densely packed, nonpolar interior.

Other interactions add to this effect. We have already met the hydrogen bonds along the backbone. A *salt bridge* is the attraction between a positively and a negatively charged side chain. A *disulfide bond* is a covalent bond between two cysteines, which ties distant parts of the chain together. At close range, weak van der Waals attractions add up over the many atoms of a packed core.

Packing also has limits, because overlapping atoms repel one another strongly. A side chain can rotate about several bonds, yet only a few arrangements occur frequently. These preferred arrangements are called *rotamers*. The backbone has its own restrictions. A Ramachandran plot shows which combinations of two backbone angles occur in known structures.

However, there are many more possible conformations of an unfolded chain than those of a tightly packed structure. To illustrate why this matters, suppose there are a million unfolded conformations and a single folded conformation. Even if the folded conformation is ten times as likely as each individual unfolded conformation, the probability of observing the folded protein is approximately one in a hundred thousand.

This is why we need to compare the *sum* of the probabilities of all the conformations belonging to each state. The free energy accounts for this multiplicity, and the state with lower free energy has higher probability at equilibrium.

{% include animation.liquid path="assets/img/blog/pd_funnel.webp" still="assets/img/blog/pd_funnel-still.webp" alt="Beads roll from the bumpy rim of a funnel into the narrow well at its bottom." caption="A schematic free-energy landscape. Each bead represents a copy of the chain, and nearby points represent similar shapes. Several paths lead to the folded state. This toy landscape illustrates folding in general." %}

Note that even the bottom of the free energy landscape has a finite width. In particular, a folded protein fluctuates among many similar conformations. When we represent LCB1 by a single set of atomic coordinates, we ignore these fluctuations as well as the surrounding water molecules.

### Stability and aggregation

For a reversible two-state transition, the melting temperature $$T_m$$ is the temperature at which folded and unfolded populations are equal. It describes a balance between populations under particular solution conditions. A different question is how readily separate chains stick together. A protein can have a stable folded state and still form aggregates. This often happens when hydrophobic patches, which would be buried in a core, are exposed on the surface.

Some of the side chains highlighted in amber appear to be exposed to water. Recall, however, that we have visualized only LCB1 in the above figure. What happens to these side chains when we consider the entire complex?

## From structure to function

Many proteins carry out their functions by binding to other molecules. In the case of LCB1, part of the surface that appeared to be exposed in the previous figure is actually in contact with the other protein. We call this region the **binding interface**. Several of the interactions that stabilize the structure of an individual protein also occur at the interface between two proteins.

{% include figure.liquid loading="eager" path="assets/img/blog/pd_contacts.png" alt="Close-ups of hydrophobic packing, a hydrogen bond, a salt bridge, and a disulfide bond in real proteins." class="img-fluid rounded mx-auto d-block" zoomable=true caption="Packing inside LCB1 and a salt bridge across its interface (PDB 7JZU), a hydrogen bond in protein G (1PGB), and a covalent disulfide bond in an antibody (1IGT). Nitrogen is blue, oxygen red, and sulfur yellow." %}

For example, the two oppositely charged groups in the salt bridge belong to different proteins. The dashed hydrogen bond in the neighboring panel joins two parts of the same protein. The distinction between folding and binding comes from which groups are joined together in a chain. The atoms themselves obey the same physics on either side of the boundary.

An antibody illustrates how little of a protein we may need to see to recognize its binding surface. A typical antibody of the kind shown below has four chains. Much of the variation that lets different antibodies recognize different molecules occurs in short loops at the tips of its arms.

{% include figure.liquid loading="eager" path="assets/img/blog/pd_antibody.png" alt="A complete antibody with two heavy chains, two light chains, and binding loops at the ends of its two arms." class="img-fluid rounded mx-auto d-block" zoomable=true caption="A mouse antibody (PDB 1IGT) has two heavy chains (purple) and two light chains (pale). The loops in rose form much of the binding surface at each tip." %}

For antibodies specifically, the target surface is called the epitope and the matching surface on the antibody is the paratope. Different antibodies can target different epitopes on the same target protein.

Can we infer how strongly two proteins bind simply by looking at the structure of the complex? Recall that to discuss the stability of a folded protein, we also had to consider the unfolded state. Similarly, we need to consider the unbound state, where water molecules can occupy the interface, side chains can rearrange, and the two proteins can translate and rotate independently.

### Affinity, specificity and function

For a simple reversible association $$A+B\rightleftharpoons AB$$, the equilibrium dissociation constant is

$$
K_d=\frac{[A][B]}{[AB]}.
$$

Brackets denote equilibrium concentrations of the indicated species. When the free concentration of B equals $$K_d$$, the concentrations of A and AB are equal. Half the A molecules are bound. A smaller $$K_d$$ means tighter binding under these conditions. *Specificity* asks how that affinity compares across different partners.

Binding can also shift the population of structures a protein adopts. This lets a change at one site affect a distant site, a phenomenon called allostery. Enzymes add another distinction. A substrate may bind tightly without reacting quickly. Catalysis depends on the free-energy barrier along the reaction path.

## Machine learning problems in protein design

We have discussed how the sequence of a protein is related to its structure and how the structure is related to its function. In protein design, we are typically given a desired function, while both the sequence and the structure are unknown. For example, the three-helix structure of LCB1 was itself part of the design.

The original work on LCB1 in 2020 used Rosetta-based calculations (<span id="cite-leman2020"></span>[Leman et al., 2020](#ref-leman2020)) and experimental screening. Rosetta considers the energy of different sequences and side-chain conformations using interactions such as those discussed above. The following ML models were developed after this work. One way of understanding the differences among these models is to consider which of the three quantities are given as inputs and which are predicted.

**From sequence to structure.** Given an amino acid sequence, we would like to predict the three-dimensional structure of the protein. This is the structure prediction problem studied by AlphaFold2 (<span id="cite-jumper2021"></span>[Jumper et al., 2021](#ref-jumper2021)), which also utilizes a multiple sequence alignment of related proteins.

{% include figure.liquid loading="eager" path="assets/img/blog/illustrations/pd_structure_prediction.svg" alt="A sequence alignment and a matrix of residue relationships inform a three-dimensional chain model." class="img-fluid rounded mx-auto d-block" width="100%" zoomable=true caption="In this simplified view of AlphaFold2, the model updates information about the alignment and about pairs of residues together. The structure module uses these representations to predict coordinates. The highlighted pair shows how distant positions along a chain can be close in space. Based on Jumper et al. (2021). <a href='/assets/img/blog/pd_alphafold_overview_source.jpg'>Architecture and experimental comparisons</a>." %}

**From structure to sequence.** Given a backbone structure, which amino acid sequences are compatible with it? This is the **inverse folding** problem studied by ProteinMPNN (<span id="cite-dauparas2022"></span>[Dauparas et al., 2022](#ref-dauparas2022)). Note that the inverse mapping is generally one-to-many. Hence, predicting a sequence different from the one in the database does not necessarily imply that the predicted sequence is incompatible with the given backbone.

**From function to structure.** In the inverse folding problem, we assumed that the backbone structure was given. What if we are only given constraints associated with a desired function? Generative models such as RFdiffusion (<span id="cite-watson2023"></span>[Watson et al., 2023](#ref-watson2023)) consider a conditional distribution over backbone structures. In the case of a three-helix protein, the structure also includes the regions connecting the helices.

One consequence of having models for these different conditional distributions is that we can measure *self-consistency*. For example, we can compare a proposed backbone with the structure predicted for a sequence associated with that backbone. Note that both structures in this comparison can be obtained computationally. This is quite different from the comparison made in the LCB1 paper.

### What does a confidence score measure?

In addition to the predicted structure, we often have access to the model's estimate of the prediction error. The information used to make a prediction varies across models. AlphaFold2 uses evolutionary information from related sequences. ESMFold (<span id="cite-lin2023"></span>[Lin et al., 2023](#ref-lin2023)) uses a protein language model and can predict a structure from one sequence without building an alignment at inference time. AlphaFold 3 (<span id="cite-abramson2024"></span>[Abramson et al., 2024](#ref-abramson2024)) extends structure prediction to complexes with other molecules, including nucleic acids and small molecules. Boltz-1 (<span id="cite-wohlwend2024"></span>[Wohlwend et al., 2024](#ref-wohlwend2024)) is another model for biomolecular complexes.

For example, consider two domains connected by a flexible linker. A model may predict the structure of each domain with high confidence while being uncertain about their relative orientation. In this case, the per-residue confidence score (pLDDT) can be high for both domains.

To understand the relative placement of the domains, we can look at the predicted aligned error (PAE), which estimates the positional error of one residue when the structures are aligned on another residue. In the above example, we may observe a small PAE within each domain and a large PAE between domains. The pTM and ipTM scores summarize the confidence in the overall arrangement and the interfaces, respectively.

It is also important to distinguish the uncertainty of a prediction from the flexibility of the protein. For example, a high crystallographic B-factor can reflect motion or disorder, whereas a low pLDDT indicates low confidence in the predicted local structure.

The confidence scores discussed above are computed by a model. Experimentally, we can ask how stable a protein is, how strongly it binds to another protein, and how closely its structure agrees with the design. We discussed the first two questions in terms of the melting temperature and the dissociation constant, respectively. Let us now return to the third question.

## What the 1.27 Å measures

In the LCB1 paper, one set of coordinates came from the design. The other came from fitting an atomic model to cryo-EM data. In [Figure 4B of the paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC7857403/figure/F4/), the authors first aligned the receptor-binding domains, the pale partners in our animation. They then compared the positions of the corresponding Cα atoms of LCB1.

Let $$x_i$$ and $$y_i$$ be the two positions of the $$i$$th such atom after this alignment. For $$n$$ matched atoms, the root mean square deviation is

$$
\mathrm{RMSD} = \sqrt{\frac{1}{n}\sum_{i=1}^n \lVert x_i-y_i\rVert^2}.
$$

For example, suppose that we translate LCB1 by 5 Å while fixing its binding partner. The squared distance between each pair of corresponding atoms is then 25 Å², resulting in an RMSD of 5 Å. If we align the two structures of LCB1 with each other, we remove the translation and obtain an RMSD of zero.

The RMSD of 1.27 Å in the paper was obtained **after aligning the receptor-binding domains**. Hence, the comparison takes into account both the structure of LCB1 and its placement relative to the receptor-binding domain. Even if the RMSD were zero, we would still need a separate experiment to determine the binding affinity, which the authors also reported.

## References

- <span id="ref-cao2020"></span>Cao, L., et al. (2020). De novo design of picomolar SARS-CoV-2 miniprotein inhibitors. *Science, 370*(6515), 426-431. [DOI](https://doi.org/10.1126/science.abd9909). <a href="#cite-cao2020" class="reversefootnote" role="doc-backlink">↩</a>
- <span id="ref-leman2020"></span>Leman, J. K., et al. (2020). Macromolecular modeling and design in Rosetta: recent methods and frameworks. *Nature Methods, 17*, 665-680. [DOI](https://doi.org/10.1038/s41592-020-0848-2). <a href="#cite-leman2020" class="reversefootnote" role="doc-backlink">↩</a>
- <span id="ref-jumper2021"></span>Jumper, J., et al. (2021). Highly accurate protein structure prediction with AlphaFold. *Nature, 596*, 583-589. [DOI](https://doi.org/10.1038/s41586-021-03819-2). <a href="#cite-jumper2021" class="reversefootnote" role="doc-backlink">↩</a>
- <span id="ref-dauparas2022"></span>Dauparas, J., et al. (2022). Robust deep learning-based protein sequence design using ProteinMPNN. *Science, 378*(6615), 49-56. [DOI](https://doi.org/10.1126/science.add2187). <a href="#cite-dauparas2022" class="reversefootnote" role="doc-backlink">↩</a>
- <span id="ref-lin2023"></span>Lin, Z., et al. (2023). Evolutionary-scale prediction of atomic-level protein structure with a language model. *Science, 379*(6637), 1123-1130. [DOI](https://doi.org/10.1126/science.ade2574). <a href="#cite-lin2023" class="reversefootnote" role="doc-backlink">↩</a>
- <span id="ref-watson2023"></span>Watson, J. L., et al. (2023). De novo design of protein structure and function with RFdiffusion. *Nature, 620*, 1089-1100. [DOI](https://doi.org/10.1038/s41586-023-06415-8). <a href="#cite-watson2023" class="reversefootnote" role="doc-backlink">↩</a>
- <span id="ref-abramson2024"></span>Abramson, J., et al. (2024). Accurate structure prediction of biomolecular interactions with AlphaFold 3. *Nature, 630*, 493-500. [DOI](https://doi.org/10.1038/s41586-024-07487-w). <a href="#cite-abramson2024" class="reversefootnote" role="doc-backlink">↩</a>
- <span id="ref-wohlwend2024"></span>Wohlwend, J., et al. (2024). Boltz-1: Democratizing Biomolecular Interaction Modeling. [bioRxiv](https://doi.org/10.1101/2024.11.19.624167). <a href="#cite-wohlwend2024" class="reversefootnote" role="doc-backlink">↩</a>
