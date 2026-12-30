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

## How close was the design?

In 2020, Cao and colleagues designed a small protein called LCB1 to bind to the spike protein of SARS-CoV-2. They drew a model of the two proteins together on a computer. Later, they used cryo-electron microscopy (cryo-EM) to see how the two actually fit together. The distance they reported between the design and the experimental structure was **1.27 Å** (<span id="cite-cao2020"></span>[Cao et al., 2020](#ref-cao2020)). An ångström is a tenth of a nanometer.

There is a small subtlety in this comparison. Suppose we take the purple protein below and lift it straight up, keeping its shape fixed. How far has it moved from the design?

{% include animation.liquid path="assets/img/blog/pd_interface.webp" still="assets/img/blog/pd_interface-still.webp" alt="A designed three-helix binder lifts off its target surface, reveals the contact patch, and returns." caption="The animation lifts and turns LCB1 (purple) to reveal where it touches the receptor-binding domain of the spike protein (pale lavender). Rose marks the contact region. Only the bound pose comes from the cryo-EM structure (PDB 7JZU)." %}

For now, ignore the turn in the animation and imagine only a translation. If we are allowed to slide the purple protein back into place before measuring the distance, the answer is zero. If we hold the pale protein fixed, the answer is the full distance we lifted it. Both comparisons are useful. The first asks whether LCB1 folded into the intended shape. The second also asks whether it sat in the right place on its partner.

To understand why these are separate questions, let's first look at what holds the purple protein together.

## What the ribbon leaves out

A protein chain is a sequence of amino acids. Once an amino acid joins the chain, we call it a *residue*. Each residue contributes the same repeating set of atoms to the backbone, with a side chain attached to a carbon called the alpha carbon, or Cα. The side chain is what distinguishes one letter of the sequence from another.

{% include figure.liquid loading="eager" path="assets/img/blog/pd_side_chains.png" alt="Ball-and-stick models of the twenty amino acids in three rows: hydrophobic, polar, and charged." class="img-fluid rounded mx-auto d-block" zoomable=true caption="The 20 standard amino acids. The pale atoms at the bottom belong to the backbone. Nitrogen is blue, oxygen red, and sulfur yellow. Hydrogen atoms are omitted, so glycine appears to have no side chain. Coordinates from PDB 1IGT." %}

For instance, glycine (G) has just a hydrogen atom for a side chain. Tryptophan (W) has two fused rings. Replacing one letter with another can therefore make quite a difference to how much space the chain occupies, even if we leave all the backbone coordinates alone.

The ribbon in the opening figure traces the backbone. Follow it from one end of LCB1 to the other and you will see the same local shape three times. The chain coils into a helix, turns, coils again, turns, and forms the last helix. All three helices belong to a single chain.

{% include figure.liquid loading="eager" path="assets/img/blog/pd_helix_sheet.png" alt="An alpha helix and two beta strands with backbone atoms inside transparent ribbons and dashed hydrogen bonds." class="img-fluid rounded mx-auto d-block" zoomable=true caption="Backbone hydrogen bonds (dashed) run along a helix and across the strands of a sheet. Both examples come from protein G (PDB 1PGB)." %}

In an **alpha helix**, a backbone oxygen forms a hydrogen bond with an N–H group four residues farther along the chain. The pattern repeats as we move down the sequence. In a **beta sheet**, the same groups form hydrogen bonds across neighboring strands. Two stretches of chain can lie side by side in a sheet even if they are far apart in the sequence.

These local patterns are called *secondary structure*. Knowing that LCB1 has three helices still leaves open how the helices pack together. Their arrangement in space is part of the chain's *tertiary structure*. Hemoglobin gives a familiar example of one more level of organization.

{% include figure.liquid loading="eager" path="assets/img/blog/pd_levels.png" alt="Hemoglobin at four levels: a sequence of letters, one helix, one folded chain, and four chains together." class="img-fluid rounded mx-auto d-block" zoomable=true caption="Four levels of structure in hemoglobin (PDB 4HHB). Follow the purple letters into a helix, the helix into a folded chain, and the chain into the four-chain assembly. The sequence is the primary structure and the arrangement of chains is the quaternary structure. Heme groups are omitted." %}

We could give a very good account of each of the four chains in hemoglobin and still know little about how they assemble. The same distinction appears in the opening animation, where we can move one protein relative to the other without disturbing a single helix.

A *fold* describes how the elements of secondary structure are arranged and connected. Proteins with very different sequences can share a fold. A single chain can also contain several *domains*, compact regions that often fold largely independently.

### Evolution and MSAs

Related proteins across species, called homologs, share a common ancestor. Lining up homologous sequences produces a multiple sequence alignment (MSA), which reveals conservation: positions that remain fixed across millions of years of evolution can indicate a structural or functional constraint.

{% include figure.liquid loading="eager" path="assets/img/blog/illustrations/pd_alignment.svg" alt="Four illustrative sequences share several columns. Two rows have a gap in the fifth column." class="img-fluid rounded mx-auto d-block" width="100%" zoomable=true caption="Read down a column to compare corresponding positions. Purple marks letters shared by all four sequences, while a dash keeps neighboring positions aligned. The short sequences are invented to illustrate conservation and gaps. <a href='/assets/img/blog/pd_msa_source.gif'>Original alignment</a>." %}

MSAs also reveal coevolution — positions whose substitutions are statistically coupled. Such couplings can provide evidence of structural contacts, although phylogeny and indirect correlations also contribute. This was the key insight behind early contact prediction methods and a core input to AlphaFold2. For ML researchers, MSAs are the protein equivalent of a large unlabeled dataset: they encode structural constraints without explicit 3D labels.

## Why the helices stay together

Look down the space between the three helices of LCB1. The ribbon drawing makes it look almost empty. Here is the same chain with some of its side chains drawn at their approximate atomic sizes.

{% include animation.liquid path="assets/img/blog/pd_core.webp" still="assets/img/blog/pd_core-still.webp" alt="A small three-helix protein turns once, showing amber hydrophobic side chains packed between its helices." caption="LCB1 viewed on its own. Hydrophobic side chains (amber) fill the gaps between helices. A few remain visible on the surface. The coordinates come from the bound structure (PDB 7JZU)." %}

Many of the amber groups are mostly carbon and hydrogen. Water molecules next to these nonpolar surfaces have fewer ways to arrange themselves while maintaining their hydrogen bonds. When the groups pack together, less nonpolar surface is exposed to water. This *hydrophobic effect* helps explain why soluble proteins often have a densely packed, nonpolar interior.

There is a cost to packing the chain this way. A loose chain can adopt many shapes, whereas a tightly packed bundle allows relatively few. To see why that matters, imagine that there are a million loose shapes and only one compact shape. Even if the compact shape is ten times as probable as any *one* loose shape, we would almost always find the chain loose.

The quantity we want to compare is the probability of the compact state against the **sum** of the probabilities of all the loose shapes. Free energy accounts for this multiplicity. At equilibrium, the state with lower free energy has higher probability.

{% include animation.liquid path="assets/img/blog/pd_funnel.webp" still="assets/img/blog/pd_funnel-still.webp" alt="Beads roll from the bumpy rim of a funnel into the narrow well at its bottom." caption="A schematic free-energy landscape. Each bead represents a copy of the chain, and nearby points represent similar shapes. Several paths lead to the folded state. This toy landscape illustrates folding in general." %}

The bottom of the funnel has some width. A folded protein still moves, and many slightly different arrangements count as the same fold. The single set of coordinates we draw for LCB1 leaves out both those fluctuations and the water around the chain.

### Stability and aggregation

For a reversible two-state transition, the melting temperature $$T_m$$ is the temperature at which folded and unfolded populations are equal. It describes a balance between populations under particular solution conditions. A different question is how readily separate chains stick together. A protein can have a stable folded state and still form aggregates.

The ribbon hides another part of the story. At close range, weak van der Waals attractions contribute to packing, but overlapping atoms repel one another strongly. A side chain can rotate about several bonds, yet only a few arrangements occur frequently. These preferred arrangements are called *rotamers*. The backbone has its own restrictions. A Ramachandran plot shows which combinations of two backbone angles occur in known structures.

Now look again at the amber groups. Some of them are on the *outside*. There is a reason to be careful about calling that surface exposed. We hid the other protein to get a good look at LCB1.

## Where one protein ends and the other begins

Put the pale surface back. Part of what looked like the outside of LCB1 now lies between the two proteins. We call the region where they meet the **binding interface**. Some of the same interactions that hold a chain together also occur across this boundary.

{% include figure.liquid loading="eager" path="assets/img/blog/pd_contacts.png" alt="Close-ups of hydrophobic packing, a hydrogen bond, a salt bridge, and a disulfide bond in real proteins." class="img-fluid rounded mx-auto d-block" zoomable=true caption="Packing inside LCB1 and a salt bridge across its interface (PDB 7JZU), a hydrogen bond in protein G (1PGB), and a covalent disulfide bond in an antibody (1IGT). Nitrogen is blue, oxygen red, and sulfur yellow." %}

For example, the two oppositely charged groups in the salt bridge belong to different proteins. The dashed hydrogen bond in the neighboring panel joins two parts of the same protein. The distinction between folding and binding comes from which groups are joined together in a chain. The atoms themselves obey the same physics on either side of the boundary.

An antibody illustrates how little of a protein we may need to see to recognize its binding surface. A typical antibody of the kind shown below has four chains. Much of the variation that lets different antibodies recognize different molecules occurs in short loops at the tips of its arms.

{% include figure.liquid loading="eager" path="assets/img/blog/pd_antibody.png" alt="A complete antibody with two heavy chains, two light chains, and binding loops at the ends of its two arms." class="img-fluid rounded mx-auto d-block" zoomable=true caption="A mouse antibody (PDB 1IGT) has two heavy chains (purple) and two light chains (pale). The loops in rose form much of the binding surface at each tip." %}

For antibodies specifically, the target surface is called the epitope and the matching surface on the antibody is the paratope. Different antibodies can target different epitopes on the same target protein.

A picture of two surfaces in contact can tell us which atoms are neighbors. How tightly the proteins bind depends also on what happens when they separate. Water can return to the interface, the side chains can rearrange, and the two proteins can translate and rotate independently. A picture of the bound state alone leaves out the other half of the comparison.

### Affinity, specificity and function

For a simple reversible association $$A+B\rightleftharpoons AB$$, the equilibrium dissociation constant is

$$
K_d=\frac{[A][B]}{[AB]}.
$$

Brackets denote equilibrium concentrations of the indicated species. When the free concentration of B equals $$K_d$$, the concentrations of A and AB are equal. Half the A molecules are bound. A smaller $$K_d$$ means tighter binding under these conditions. *Specificity* asks how that affinity compares across different partners.

Binding can also shift the population of structures a protein adopts. This lets a change at one site affect a distant site, a phenomenon called allostery. Enzymes add another distinction. A substrate may bind tightly without reacting quickly. Catalysis depends on the free-energy barrier along the reaction path.

## Which way does the model run?

In protein structure prediction, we are given a sequence and want to know its three-dimensional structure. In protein design, we often start with a property we want, and even the sequence is unknown. For LCB1 the starting point was a desired interaction with another protein. The three-helix bundle was part of the answer.

Cao and colleagues used Rosetta-based calculations (<span id="cite-leman2020"></span>[Leman et al., 2020](#ref-leman2020)) and experimental screening in 2020. The following ML models came later. It helps to distinguish them by asking which parts of the picture we give to the model.

Suppose we erase the side chains from a drawing of a protein but keep the backbone. Which letters could have occupied those positions? This is **inverse folding**, the problem studied by ProteinMPNN (<span id="cite-dauparas2022"></span>[Dauparas et al., 2022](#ref-dauparas2022)). The word *inverse* can be misleading. Several sequences can be compatible with nearly the same backbone. A model that assigns probability to a different sequence from the one in the database may have found a perfectly plausible answer.

Erase the backbone as well, and we have a different problem. Where should the chain run in three dimensions? A generative model such as RFdiffusion (<span id="cite-watson2023"></span>[Watson et al., 2023](#ref-watson2023)) can sample backbone shapes. Even the turns connecting the three helices, which we barely noticed in the ribbon drawing, are now part of what the model has to account for.

Finally, suppose we have only the letters and ask for the structure again. This is the direction familiar from AlphaFold2 (<span id="cite-jumper2021"></span>[Jumper et al., 2021](#ref-jumper2021)). If the predicted backbone agrees with the one we started from, we have a useful measure of *self-consistency*. We can compute it without ever observing a molecule. That makes it especially important to say where the two structures in a comparison came from.

{% include figure.liquid loading="eager" path="assets/img/blog/illustrations/pd_structure_prediction.svg" alt="A sequence alignment and a matrix of residue relationships inform a three-dimensional chain model." class="img-fluid rounded mx-auto d-block" width="100%" zoomable=true caption="In this simplified view of AlphaFold2, the model updates information about the alignment and about pairs of residues together. The structure module uses these representations to predict coordinates. The highlighted pair shows how distant positions along a chain can be close in space. Based on Jumper et al. (2021). <a href='/assets/img/blog/pd_alphafold_overview_source.jpg'>Architecture and experimental comparisons</a>." %}

### What does a confidence score measure?

AlphaFold2 uses evolutionary information from related sequences. ESMFold (<span id="cite-lin2023"></span>[Lin et al., 2023](#ref-lin2023)) uses a protein language model and can predict a structure from one sequence without building an alignment at inference time. AlphaFold 3 (<span id="cite-abramson2024"></span>[Abramson et al., 2024](#ref-abramson2024)) extends structure prediction to complexes with other molecules, including nucleic acids and small molecules. Boltz-1 (<span id="cite-wohlwend2024"></span>[Wohlwend et al., 2024](#ref-wohlwend2024)) is another model for biomolecular complexes.

Imagine two domains joined by a flexible linker. We might know the shape of each domain very well and still be unsure how they sit relative to one another. A per-residue confidence score such as pLDDT can be high throughout both domains. The predicted aligned error (PAE) asks how far off one residue may be when the structures are aligned on another. We could see small errors within either domain and large errors between them. The pTM and ipTM scores summarize confidence in the overall arrangement and the interfaces, respectively.

"How well defined is that loop?" is a subtler one. A high crystallographic B-factor can reflect motion or disorder, while a low pLDDT indicates that the predictor is uncertain. The two are not interchangeable measures of flexibility.

These scores express a model's uncertainty. A melting temperature, an equilibrium dissociation constant and a structural deviation answer three different experimental questions. The last of these brings us back to the opening figure.

## What the 1.27 Å measures

In the LCB1 paper, one set of coordinates came from the design. The other came from fitting an atomic model to cryo-EM data. In [Figure 4B of the paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC7857403/figure/F4/), the authors first aligned the receptor-binding domains, the pale partners in our animation. They then compared the positions of the corresponding Cα atoms of LCB1.

Let $$x_i$$ and $$y_i$$ be the two positions of the $$i$$th such atom after this alignment. For $$n$$ matched atoms, the root mean square deviation is

$$
\mathrm{RMSD} = \sqrt{\frac{1}{n}\sum_{i=1}^n \lVert x_i-y_i\rVert^2}.
$$

Now we can answer the opening question exactly. Lift the purple protein by 5 Å. Every atom moves by 5 Å, so each term in the sum is 25 Å². Averaging and taking the square root gives 5 Å. If we align the purple proteins to each other instead, we undo the translation and get zero.

The authors got 1.27 Å **with the pale partners aligned**. That is the interesting part of the result. The three helices lay close to where the designers had drawn them on another molecule. The paper also reports separate measurements of binding strength. Even a perfect zero in our thought experiment would leave that quantity unknown.

## References

- <span id="ref-cao2020"></span>Cao, L., et al. (2020). De novo design of picomolar SARS-CoV-2 miniprotein inhibitors. *Science, 370*(6515), 426-431. [DOI](https://doi.org/10.1126/science.abd9909). <a href="#cite-cao2020" class="reversefootnote" role="doc-backlink">↩</a>
- <span id="ref-leman2020"></span>Leman, J. K., et al. (2020). Macromolecular modeling and design in Rosetta: recent methods and frameworks. *Nature Methods, 17*, 665-680. [DOI](https://doi.org/10.1038/s41592-020-0848-2). <a href="#cite-leman2020" class="reversefootnote" role="doc-backlink">↩</a>
- <span id="ref-jumper2021"></span>Jumper, J., et al. (2021). Highly accurate protein structure prediction with AlphaFold. *Nature, 596*, 583-589. [DOI](https://doi.org/10.1038/s41586-021-03819-2). <a href="#cite-jumper2021" class="reversefootnote" role="doc-backlink">↩</a>
- <span id="ref-dauparas2022"></span>Dauparas, J., et al. (2022). Robust deep learning-based protein sequence design using ProteinMPNN. *Science, 378*(6615), 49-56. [DOI](https://doi.org/10.1126/science.add2187). <a href="#cite-dauparas2022" class="reversefootnote" role="doc-backlink">↩</a>
- <span id="ref-lin2023"></span>Lin, Z., et al. (2023). Evolutionary-scale prediction of atomic-level protein structure with a language model. *Science, 379*(6637), 1123-1130. [DOI](https://doi.org/10.1126/science.ade2574). <a href="#cite-lin2023" class="reversefootnote" role="doc-backlink">↩</a>
- <span id="ref-watson2023"></span>Watson, J. L., et al. (2023). De novo design of protein structure and function with RFdiffusion. *Nature, 620*, 1089-1100. [DOI](https://doi.org/10.1038/s41586-023-06415-8). <a href="#cite-watson2023" class="reversefootnote" role="doc-backlink">↩</a>
- <span id="ref-abramson2024"></span>Abramson, J., et al. (2024). Accurate structure prediction of biomolecular interactions with AlphaFold 3. *Nature, 630*, 493-500. [DOI](https://doi.org/10.1038/s41586-024-07487-w). <a href="#cite-abramson2024" class="reversefootnote" role="doc-backlink">↩</a>
- <span id="ref-wohlwend2024"></span>Wohlwend, J., et al. (2024). Boltz-1: Democratizing Biomolecular Interaction Modeling. [bioRxiv](https://doi.org/10.1101/2024.11.19.624167). <a href="#cite-wohlwend2024" class="reversefootnote" role="doc-backlink">↩</a>
