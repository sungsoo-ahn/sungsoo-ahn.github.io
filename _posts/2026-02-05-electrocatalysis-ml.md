---
layout: post
title: "Heterogeneous Electrocatalysis"
date: 2026-02-05
last_updated: 2026-12-30
description: "Why oxygen can bind too tightly to a fuel-cell electrode, and what an adsorption energy tells us about the voltage."
post_type: tutorial
authors: ["Sungsoo Ahn"]
order: 1
series: ml-for-science
series_title: "ML for Science Foundations"
series_description: "A guided route through scientific ML topics: quantum chemistry, equivariant molecular models, electrocatalysis, and protein design."
series_order: 3
categories: [materials-science]
tags: [electrocatalysis, renewable-energy, machine-learning, density-functional-theory]
toc:
  sidebar: left
related_posts: false
published: true
---

<p style="color: #666; font-size: 0.9em; margin-bottom: 1.5em;">
<em>Note: This introduction follows <span id="cite-zitnick2020"></span><a href="#ref-zitnick2020">Zitnick et al. (2020)</a> for fuel cells and idealized catalyst screening, then <span id="cite-tran2023"></span><a href="#ref-tran2023">Tran et al. (2023)</a> and <span id="cite-shuaibi2025"></span><a href="#ref-shuaibi2025">Shuaibi et al. (2025)</a> for oxides and solid–liquid interfaces. For background, see the earlier posts on <a href="/blog/2026/quantum-chemistry-dft/">DFT</a> and <a href="/blog/2026/spherical-equivariant-layers/">equivariant GNNs</a>.</em>
</p>

## Why would weaker binding help?

A hydrogen fuel cell takes in hydrogen and oxygen and produces water. To get electricity out of the reaction, we separate the two gases. At one electrode, hydrogen splits into protons and electrons. The protons cross a membrane. The electrons have to go around, through whatever we want to power.

{% include figure.liquid loading="eager" path="assets/img/blog/ec_fuel_cell.svg" alt="Hydrogen and oxygen enter opposite electrodes; protons cross the membrane and electrons flow through an external circuit." class="img-fluid rounded z-depth-1 mx-auto d-block" max-width="650px" zoomable=true caption="Schematic of a PEM fuel cell. Hydrogen enters at the anode (left, red), is split into protons and electrons. Protons pass through the membrane (gold center), electrons flow through an external circuit (top) to power a load. At the cathode (right, blue), oxygen combines with protons and electrons to form water. Adapted from Zitnick et al. (2020)." %}

At the other electrode, the cathode, oxygen meets the protons and electrons. In an acidic cell the net **oxygen reduction reaction** (ORR) is

$$
\mathrm{O_2}+4\mathrm{H}^++4e^-\longrightarrow 2\mathrm{H_2O}.
$$

The electrons arrive through a solid, and the molecules approach it from another phase. The reaction takes place where the phases meet. This is why we call it *heterogeneous electrocatalysis*.

Suppose a new electrode binds oxygen more strongly than platinum does. Should we expect a better fuel cell? It sounds promising if we think only about getting oxygen onto the surface. But the same patch of surface has to turn over many times. What happens to the oxygen left there after the first water molecule leaves?

## Following one site

Use a star to denote an empty site. When a molecule attaches to it, we call the process *adsorption*. We will follow one possible pathway in which the oxygen atoms stay together through the first electron transfer. Each line below consumes one proton and one electron, omitted from the arrows to make the surface species easy to follow.

$$
\begin{aligned}
*+\mathrm{O_2}&\longrightarrow *\mathrm{OOH}\\
*\mathrm{OOH}&\longrightarrow *\mathrm{O}+\mathrm{H_2O}\\
*\mathrm{O}&\longrightarrow *\mathrm{OH}\\
*\mathrm{OH}&\longrightarrow *+\mathrm{H_2O}.
\end{aligned}
$$

The star reappears on the last line. Add the four lines and all the intermediate species cancel, leaving the overall reaction. This cancellation is a useful constraint on any proposal to improve the electrode.

Imagine lowering the free energy of adsorbed OH by 0.2 eV while holding every other state fixed. The third step now releases 0.2 eV more free energy. The fourth releases 0.2 eV less. We have made it easier to form OH and harder to clear the site. The net free-energy change is exactly the same.

This trade-off is one reason for the **Sabatier principle**. If the surface binds too weakly, it is difficult to form the first intermediate. If it binds too strongly, intermediates can accumulate and leave few sites available. The most active materials often lie somewhere in between (<span id="cite-norskov2004"></span>[Nørskov et al., 2004](#ref-norskov2004), <span id="cite-norskov2009"></span>[Nørskov et al., 2009](#ref-norskov2009)).

{% include figure.liquid loading="eager" path="assets/img/blog/ec_volcano_plot.svg" alt="Schematic volcano-shaped activity envelope between strong-binding and weak-binding limits." class="img-fluid rounded z-depth-1 mx-auto d-block" max-width="650px" zoomable=true caption="Schematic ORR volcano: activity versus oxygen adsorption energy, balancing strong- and weak-binding limitations. The metal coordinates are approximate teaching values, not digitized measurements or a quantitative ranking. Based on Nørskov et al. (2004), as discussed in Zitnick et al. (2020)." %}

Free-energy differences tell us which direction is favorable. Even a downhill step can be slow if the atoms must pass through a high-energy configuration along the way. This activation barrier matters for the current we can draw. We can still learn something about the voltage before we know any of the barriers.

## How much voltage can we keep?

At standard conditions near room temperature, the reversible voltage of the hydrogen–oxygen cell is about 1.23 V. Take the hydrogen electrode as our zero. At zero cathode potential, the four reductions together release about $$4\times1.23=4.92$$ eV per oxygen molecule. Raising the cathode potential by one volt makes each one-electron reduction less favorable by one eV. That energy is available as electrical work.

Let $$g_i$$ denote the free energy *released* in step $$i$$ at zero potential. In the simple model where each step transfers one electron and the adsorption energies otherwise stay fixed, its free-energy change at potential $$U$$ is

$$
\Delta G_i(U)=-g_i+eU,
$$

where $$e$$ is the positive elementary charge. The largest potential at which all four steps are downhill or level is therefore $$U_L=\min_i g_i/e$$. We call it the *limiting potential*.

Since the four releases sum to 4.92 eV, their minimum can equal the average of 1.23 eV only if all four are equal. In that ideal case the two middle steps together would release 2.46 eV. Look again at the reaction sequence. Those two steps start at OOH and end at OH, with the intermediate O canceling out.

{% include figure.liquid loading="eager" path="assets/img/blog/ec_scaling_relations.svg" alt="Illustrative linear relation between hydroxyl and hydroperoxyl adsorption energies, with a candidate below the trend." class="img-fluid rounded z-depth-1 mx-auto d-block" max-width="650px" zoomable=true caption="Schematic OH–OOH adsorption-energy correlation, not an activity heat map. The purple dashed line has an offset of 3.2 eV; the green star illustrates a smaller 2.46 eV gap. Metal coordinates are illustrative, not measured data. Moving off the line changes the descriptor trade-off but does not by itself establish an ideal catalyst. Based on Zitnick et al. (2020)." %}

For many related sites, the gap between OOH and OH is closer to **3.2 eV** under the usual water and hydrogen reference convention. Both attach through oxygen, so a change that stabilizes one often stabilizes the other. This empirical correlation is called a *scaling relation*.

Take 3.2 eV as exact for a moment. The first and last steps now have just $$4.92-3.20=1.72$$ eV to share. At least one releases at most 0.86 eV. Even with the best split, we lose at least $$1.23-0.86=0.37$$ V relative to the reversible voltage.

That number is a consequence of the assumed gap and pathway. It is easy to see what would invalidate it. If the two intermediates occupy chemically different sites, we need to check their energies separately. And even a site with the ideal gap could have an unfavorable O intermediate or a large activation barrier.

## Which surface did we calculate?

So far we have spoken of the OH energy as though each metal came with one number. Consider a single crystal of platinum. Cut it in two different directions and look straight down at the atoms left on top.

{% include figure.liquid loading="eager" path="assets/img/blog/ec_facets.svg" alt="A central atom has four nearest neighbors in a square layer and six in a triangular layer." class="img-fluid mx-auto d-block" zoomable=true caption="Top layers of two ideal face-centered cubic facets, drawn at the same nearest-neighbor spacing. Purple highlights the central atom and its nearest neighbors in the plane. Atoms below the surface are omitted." %}

The labels (100) and (111) specify the orientation of the cut. Even after choosing the square face, we have another choice to make. Where should the oxygen sit?

{% include figure.liquid loading="eager" path="assets/img/blog/ec_sites.svg" alt="An oxygen atom sits above one atom, between two atoms, or over the center of a square of four atoms." class="img-fluid mx-auto d-block" zoomable=true caption="Three starting placements on the same square surface, seen at an angle. Lines mark the nearest surface atoms in each idealized geometry. The actual heights and preferred site depend on the material." %}

A density functional theory (DFT) calculation gives us an energy and forces on the atoms. We move the atoms to lower the energy and repeat until the forces are small. This is a *relaxation*. Two starting placements may relax to the same structure, or they may settle in distinct local minima. A single relaxation tells us little about the minima we missed.

The Open Catalyst 2020 dataset (OC20) made this search concrete for machine learning (<span id="cite-chanussot2021"></span>[Chanussot et al., 2021](#ref-chanussot2021)). Across alloys, even two bridge sites on the same face can present different pairs of elements to oxygen. We have to specify the local arrangement as well as the bulk composition.

## What changes on an oxide?

Consider the reverse reaction, oxygen evolution during water splitting. This brings us to oxide catalysts and an additional ambiguity in our drawing. On a metal, we could identify the adsorbed oxygen by its element. On an oxide, oxygen is already part of the crystal. Even cuts with the same orientation can leave different layers exposed. The identity of the outermost layer is called the *termination*.

{% include figure.liquid loading="eager" path="assets/img/blog/ec_oxide_terminations.png" alt="Three oxide-surface terminations with distinct exposed atoms and adsorption sites." class="img-fluid rounded z-depth-1 mx-auto d-block" max-width="700px" zoomable=true caption="Surface terminations of rutile (110). (a) Three possible terminations (T1, T2, T3) obtained by cutting at different depths. The dashed blue box marks the surface unit cell. (b) Labeled surface oxygen sites — removing any subset of these creates vacancy defects, each configuration with different catalytic properties. Adapted from Tran et al. (2023)." %}

This matters for the 0.37 V calculation. Suppose we know how strongly a particular oxide binds OH. How precisely can we infer its OOH energy?

{% include figure.liquid loading="eager" path="assets/img/blog/ec_oxide_scaling.png" alt="Two scatter plots comparing adsorption energies across oxide surfaces and adsorbates." class="img-fluid rounded z-depth-1" zoomable=true caption="Each point compares two adsorption energies. Follow a narrow vertical strip in the OOH versus OH panel to see the range of OOH energies at similar OH energy. Red denotes oxides and blue denotes the metal comparison. Adapted from Tran et al. (2023)." %}

The OC22 oxide data show a trend with considerable scatter ([Tran et al., 2023](#ref-tran2023)). That scatter gives a reason to compute the second energy. It does not tell us which points correspond to stable surfaces under operating conditions.

There is also water on the other side of the interface. A water molecule can form a hydrogen bond with OH, or occupy a site we had assumed empty. Even if we keep the slab fixed, thermal motion changes that neighborhood. The OC25 work ([Shuaibi et al., 2025](#ref-shuaibi2025)) brings explicit liquid configurations into the learning problem. An energy evaluated for one arrangement of water is only one contribution to the free energy we used above.

## What should a learned model get right?

Return to the three placements on the square face. Suppose we can afford a DFT calculation for only one. A learned interatomic potential can predict energies and forces cheaply enough to relax all three first. We can then spend the DFT calculation on the most promising structure. AdsorbML applies this idea to much larger sets of initial placements (<span id="cite-lan2023"></span>[Lan et al., 2023](#ref-lan2023)).

This gives a more specific test of the model than its average energy error. If it shifts all three energies by the same amount, it still selects the same site. A smaller error concentrated on the best site can cause us to discard it. For this task we care about the energy of the best structure that survives selection.

In our group, CatFlow (<span id="cite-kim2026"></span>[Kim et al., 2026](#ref-kim2026)) tackles the preceding question of which structures to propose. It generates the slab and the adsorbed species together. The distinction is familiar from the drawing. A fourfold hollow is a natural proposal on the square face. The triangular face has a different set of hollows.

Finally, suppose the calculation confirms that the new surface binds OH more strongly. We can now give a precise answer to the opening question. If removing OH already limited the voltage, stabilizing it further makes that step worse. If forming OH was limiting, the same change can help until another step takes over. To decide between those cases, we need to know where the energy went in the rest of the cycle.

## References

- <span id="ref-zitnick2020"></span>Zitnick, C. L., Chanussot, L., Das, A., Goyal, S., Heras-Domingo, J., Ho, C., ... & Ulissi, Z. W. (2020). An introduction to electrocatalyst design using machine learning for renewable energy storage. [arXiv:2010.09435](https://arxiv.org/abs/2010.09435). <a href="#cite-zitnick2020" class="reversefootnote" role="doc-backlink">↩</a>
- <span id="ref-chanussot2021"></span>Chanussot, L., Das, A., Goyal, S., Lavril, T., Shuaibi, M., Riviere, M., ... & Zitnick, C. L. (2021). Open Catalyst 2020 (OC20) dataset and community challenges. *ACS Catalysis, 11*(10), 6059-6072. [DOI](https://doi.org/10.1021/acscatal.0c04525). <a href="#cite-chanussot2021" class="reversefootnote" role="doc-backlink">↩</a>
- <span id="ref-norskov2004"></span>Nørskov, J. K., Rossmeisl, J., Logadottir, A., Lindqvist, L., Kitchin, J. R., Bligaard, T. & Jónsson, H. (2004). Origin of the overpotential for oxygen reduction at a fuel-cell cathode. *J. Phys. Chem. B, 108*(46), 17886-17892. [DOI](https://doi.org/10.1021/jp047349j). <a href="#cite-norskov2004" class="reversefootnote" role="doc-backlink">↩</a>
- <span id="ref-norskov2009"></span>Nørskov, J. K., Bligaard, T., Rossmeisl, J. & Christensen, C. H. (2009). Towards the computational design of solid catalysts. *Nature Chemistry, 1*, 37-46. [DOI](https://doi.org/10.1038/nchem.121). <a href="#cite-norskov2009" class="reversefootnote" role="doc-backlink">↩</a>
- <span id="ref-tran2023"></span>Tran, R., Lan, J., Shuaibi, M., Wood, B. M., Goyal, S., Das, A., ... & Zitnick, C. L. (2023). The Open Catalyst 2022 (OC22) dataset and challenges for oxide electrocatalysts. *ACS Catalysis, 13*(5), 3066-3084. [DOI](https://doi.org/10.1021/acscatal.2c05426). <a href="#cite-tran2023" class="reversefootnote" role="doc-backlink">↩</a>
- <span id="ref-shuaibi2025"></span>Shuaibi, M., Choubisa, H., Engel, M., Wood, B. M., Musielewicz, J., Comer, B., ... & Zitnick, C. L. (2025). Open Catalyst 2025 (OC25): dataset and models for the solid-liquid interface. [arXiv:2509.17862](https://arxiv.org/abs/2509.17862). <a href="#cite-shuaibi2025" class="reversefootnote" role="doc-backlink">↩</a>
- <span id="ref-lan2023"></span>Lan, J., Palizhati, A., Shuaibi, M., Wood, B. M., Wander, B., Das, A., ... & Zitnick, C. L. (2023). AdsorbML: a leap in efficiency for adsorption energy calculations using generalizable machine learning potentials. *npj Computational Materials, 9*, 172. [DOI](https://doi.org/10.1038/s41524-023-01121-5). <a href="#cite-lan2023" class="reversefootnote" role="doc-backlink">↩</a>
- <span id="ref-kim2026"></span>Kim, M., Kim, N., Kim, H. & Ahn, S. (2026). CatFlow: co-generation of slab-adsorbate systems via flow matching. [arXiv:2602.05372](https://arxiv.org/abs/2602.05372). <a href="#cite-kim2026" class="reversefootnote" role="doc-backlink">↩</a>
