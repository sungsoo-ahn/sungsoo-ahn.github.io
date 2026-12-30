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
<em>Note: This introduction follows <span id="cite-zitnick2020"></span><a href="#ref-zitnick2020">Zitnick et al. (2020)</a> for energy storage and idealized catalyst screening, then <span id="cite-tran2023"></span><a href="#ref-tran2023">Tran et al. (2023)</a> and <span id="cite-shuaibi2025"></span><a href="#ref-shuaibi2025">Shuaibi et al. (2025)</a> for oxides and solid–liquid interfaces. It connects the earlier posts on <a href="/blog/2026/quantum-chemistry-dft/">DFT</a> and <a href="/blog/2026/spherical-equivariant-layers/">equivariant GNNs</a> to catalyst discovery.</em>
</p>

## Introduction

The design problem is to find a catalyst[^catalyst] material that achieves a target adsorption energy[^adsenergy] for a given chemical reaction.

The Sabatier principle says a catalyst must balance binding intermediates[^intermediate] against releasing products. In a descriptor-based screening model, scaling relations can reduce several adsorption energies to one approximate coordinate. That coordinate helps predict activity within the model; it does not determine a real catalyst's selectivity, stability, and operating performance on its own.

The search space is too large for exhaustive DFT. Catalyst surfaces are built from ~40 candidate metals in alloys of 1–3 elements, cut along different crystal facets,[^facet] with multiple binding sites[^bindingsite] per surface. Combined with 82 relevant adsorbate[^adsorbate] molecules, the number of candidate configurations runs into the billions. The OC20 benchmark made this scale concrete for machine learning (<span id="cite-chanussot2021"></span>[Chanussot et al., 2021](#ref-chanussot2021)). Evaluating each one requires a DFT relaxation[^dftrelax] — an iterative quantum-mechanical simulation costing hours to days per candidate. Exhaustive evaluation is infeasible.

For ML, the problem is direct: learn a surrogate from material structure to adsorption energy, then search or generate candidates that hit the target. The rest of this post explains where the target comes from, why the search space has this structure, and why exhaustive search fails.

## The Energy Storage Problem

Renewable electricity from solar and wind is intermittent. Solar output peaks at midday, while demand often peaks in the evening, creating the mismatch known as the duck curve.[^duckcurve] Storage is one way to address this mismatch, alongside transmission, demand response, and other sources of flexibility.

{% include figure.liquid loading="eager" path="assets/img/blog/ec_duck_curve.png" alt="Hourly electricity demand and renewable generation illustrating a mismatch between supply and demand." class="img-fluid rounded z-depth-1" zoomable=true caption="California hourly energy demand. The green area shows wind and solar generation peaking midday while total demand (black) peaks in the evening — the 'duck curve.' The gap must be filled by other sources or storage. Adapted from Zitnick et al. (2020)." %}

The 2020 comparison in [Zitnick et al.](#ref-zitnick2020) illustrates the trade-offs below. Its efficiencies and cost estimates describe that study's assumptions, not a current market assessment:

- **Pumped-storage hydropower (PSH):** the study reports 70–80% round-trip efficiency. Suitable elevations, reservoirs, and siting constrain deployment.
- **Batteries:** the study uses a broad 60–95% efficiency range. The economic comparison depends on battery technology, storage duration, utilization, and installation cost.
- **Hydrogen energy storage (HES):** Use excess electricity to split water (electrolysis),[^electrolysis] store the hydrogen, and convert it back to electricity in a fuel cell[^fuelcell] when needed. Round-trip efficiency is lower (~35%), but hydrogen can be stored in bulk at low cost — underground caverns, pressurized tanks, or converted to methane for existing natural gas infrastructure.

The efficiency gap is real: HES wastes roughly two-thirds of the input energy.[^heseff] But efficiency is not the only constraint. At grid scale, the relevant quantity is the total cost of stored energy. [Zitnick et al. (2020)](#ref-zitnick2020) estimate HES at 113 USD/MWh, competitive with batteries for multi-day storage because cheap bulk hydrogen storage can offset the efficiency loss.

Catalysts are one important cost and efficiency constraint. Electrolyzers and fuel cells require electrocatalysts[^electrocatalyst] to drive reactions at practical rates, but the relevant materials differ by device and electrode. Platinum is important for PEM fuel cells and hydrogen electrodes; acidic oxygen evolution in PEM electrolyzers motivates the iridium-oxide discussion below. Storage infrastructure and balance-of-plant costs also matter.

{% include figure.liquid loading="eager" path="assets/img/blog/ec_energy_cycle.svg" alt="Renewable electricity powers an electrolyzer; hydrogen storage feeds a fuel cell that returns electricity and water." class="img-fluid rounded z-depth-1" zoomable=true caption="The hydrogen energy storage cycle. Renewable electricity powers an electrolyzer that splits water into hydrogen. The diagram follows hydrogen storage; conversion to methane would require an additional methanation process not shown here. Fuel cells convert stored fuel back to electricity for the grid. Adapted from Zitnick et al. (2020)." %}

---

## Fuel Cells and Electrolyzers

The previous section identified catalysts as one constraint on hydrogen energy storage. The catalysis occurs inside two devices: the electrolyzer, which converts electricity into hydrogen, and the fuel cell, which converts hydrogen back into electricity. Their internal structure reveals the specific reactions a catalyst must accelerate, and why those reactions are hard.

A proton exchange membrane (PEM) fuel cell converts hydrogen and oxygen into electricity and water. It has three layers:

- **Anode:**[^anodecathode] Hydrogen gas arrives and is split into protons and electrons: $$\text{H}_2 \rightarrow 2\text{H}^+ + 2e^-$$.
- **Membrane:** A polymer electrolyte[^electrolyte] that conducts protons (H$$^+$$) but blocks electrons, forcing them through an external circuit — producing useful electrical current.
- **Cathode:** Oxygen combines with the protons and electrons to form water: $$\tfrac{1}{2}\text{O}_2 + 2\text{H}^+ + 2e^- \rightarrow \text{H}_2\text{O}$$.

An electrolyzer runs the same reactions in reverse: apply a voltage to split water into hydrogen and oxygen. Both devices need a catalyst at each electrode[^electrode] to make the reactions proceed fast enough to be practical.

{% include figure.liquid loading="eager" path="assets/img/blog/ec_fuel_cell.svg" alt="Hydrogen and oxygen enter opposite electrodes; protons cross the membrane and electrons flow through an external circuit." class="img-fluid rounded z-depth-1 mx-auto d-block" max-width="650px" zoomable=true caption="Schematic of a PEM fuel cell. Hydrogen enters at the anode (left, red), is split into protons and electrons. Protons pass through the membrane (gold center), electrons flow through an external circuit (top) to power a load. At the cathode (right, blue), oxygen combines with protons and electrons to form water. Adapted from Zitnick et al. (2020)." %}

### The Platinum Problem

The following numbers are historical motivation from the 2020 perspective, not present-day reserve or cost estimates.

Platinum is the best-known catalyst for both the hydrogen oxidation reaction at the anode and the oxygen reduction reaction[^orr] at the cathode. It sits near the peak of the activity volcano, explained below: it binds reactants strongly enough to catalyze the reaction, but weakly enough to release products.

Cost and scarcity dominate:

- Platinum accounts for over 40% of fuel cell capital costs when including the support structures needed for adequate power density ([Zitnick et al., 2020](#ref-zitnick2020)).
- To supply 35 TWh/day of electricity via HES would require ~2,000 metric tons of platinum. Known world reserves are ~70,000 metric tons.[^ptreserves]
- A survey of automotive fuel cell experts found that 76% identified platinum cost as the primary barrier to reducing fuel cell costs.

Research suggests a 90% reduction in platinum loading may be achievable, and platinum-free catalysts are an active research area. Finding them requires searching a large materials space, where each candidate is expensive to evaluate.

---

## Electrocatalysis

**Heterogeneous catalysis**[^heterogeneous] involves a reaction between a solid surface, the catalyst, and gas- or liquid-phase reactants. The catalyst is not consumed; it provides a surface where reactants can adsorb,[^adsorption] react, and desorb as products.

{% include figure.liquid loading="eager" path="assets/img/blog/ec_adsorption_types.png" alt="Potential-energy curves contrasting a deep chemisorption well with a shallower physisorption well." class="img-fluid rounded z-depth-1 mx-auto d-block" max-width="650px" zoomable=true caption="Potential energy as a function of distance between an adsorbate and a surface. Physisorption (gold) is a weak van der Waals attraction. Chemisorption (blue) involves forming a chemical bond — the deeper well corresponds to an adsorption energy used as a descriptor in catalyst screening. Adapted from Zitnick et al. (2020)." %}

Suppose a new electrode binds oxygen more strongly than platinum does. Should we expect a better fuel cell? It sounds promising if we think only about getting oxygen onto the surface. But the same patch of surface has to turn over many times. What happens to the oxygen left there after the first water molecule leaves?

### Two pathways for oxygen reduction

Use a star to denote an empty site. When a molecule attaches to it, we call the process *adsorption*. We will follow one possible pathway in which the oxygen atoms stay together through the first electron transfer. Each line below consumes one proton and one electron, omitted from the arrows to make the surface species easy to follow.

$$
\begin{aligned}
*+\mathrm{O_2}&\longrightarrow *\mathrm{OOH}\\
*\mathrm{OOH}&\longrightarrow *\mathrm{O}+\mathrm{H_2O}\\
*\mathrm{O}&\longrightarrow *\mathrm{OH}\\
*\mathrm{OH}&\longrightarrow *+\mathrm{H_2O}.
\end{aligned}
$$

The star reappears on the last line. Add the four lines and all the intermediate species cancel, leaving the overall reaction $$\mathrm{O_2}+4\mathrm{H}^++4e^-\longrightarrow 2\mathrm{H_2O}$$. This cancellation is a useful constraint on any proposal to improve the electrode.

Imagine lowering the free energy of adsorbed OH by 0.2 eV while holding every other state fixed. The third step now releases 0.2 eV more free energy. The fourth releases 0.2 eV less. We have made it easier to form OH and harder to clear the site. The net free-energy change is exactly the same.

Alternatively, the O–O bond can break before the first proton transfer. The following dissociative pathway[^dissociative] is written per oxygen atom, so we need two copies to account for a whole oxygen molecule.

$$\tfrac{1}{2}\text{O}_2 + * \;\longrightarrow\; *\text{O}$$

$$*\text{O} + \text{H}^+ + e^- \;\longrightarrow\; *\text{OH}$$

$$*\text{OH} + \text{H}^+ + e^- \;\longrightarrow\; \text{H}_2\text{O} + *$$

Each step involves an adsorbate ($$*$$O or $$*$$OH) bound to the catalyst surface. The reaction proceeds through these intermediate states, and the catalyst is regenerated at the end — the binding site $$*$$ is freed.

### Gibbs Free Energy and Reaction Barriers

Each step has a Gibbs free energy change $$\Delta G$$, which determines whether the step is thermodynamically favorable ($$\Delta G < 0$$) or requires energy input ($$\Delta G > 0$$). Gibbs free energy is:

$$G = H - TS$$

where $$H$$ is enthalpy,[^enthalpy] $$T$$ is temperature, and $$S$$ is entropy.[^gibbs]

A catalyst works by lowering the activation energy[^activationenergy] barriers between steps — not by changing the overall thermodynamics (the total $$\Delta G$$ from reactants to products is fixed), but by providing an alternative pathway with lower barriers.

{% include figure.liquid loading="eager" path="assets/img/blog/ec_activation_energy.svg" alt="Schematic reaction-energy profile with an activation barrier between reactants and products." class="img-fluid rounded z-depth-1" zoomable=true caption="Schematic reaction profile for oxygen dissociation, with an illustrative 0.62 eV barrier and −1.5 eV state-energy difference. These values are teaching examples, not newly computed measurements. A catalyst changes the reaction pathway and its barriers; it does not change the net free-energy difference between fixed reactant and product states. Based on Zitnick et al. (2020)." %}

The key screening quantity is the adsorption energy: how strongly each intermediate binds to the surface. If binding is too strong, the intermediate cannot desorb and the catalyst is "poisoned." If binding is too weak, the intermediate never forms.

{% include figure.liquid loading="eager" path="assets/img/blog/ec_gibbs_energy.svg" alt="Stepwise free energies for illustrative platinum and nickel oxygen-reduction pathways." class="img-fluid rounded z-depth-1" zoomable=true caption="Schematic intermediate-state free energies for ORR on Pt(111) (blue) and Ni(111) (rose). Strong oxygen binding on Ni makes the step energies uneven. The lines connect state energies; transition states are not shown, so activation barriers cannot be read from this plot. Illustrative values based on the discussion in Zitnick et al. (2020)." %}

---

## The Sabatier Principle

> **The Sabatier principle.** The optimal catalyst binds reaction intermediates neither too strongly nor too weakly. Too strong, and products cannot desorb. Too weak, and reactants cannot adsorb. Maximum activity occurs at an intermediate binding strength.
{: .block-definition }

This qualitative principle becomes quantitative through the Brønsted-Evans-Polanyi (BEP) relations: across a family of catalysts, the activation energy $$E_a$$ for a given elementary step is linearly related to the reaction energy $$\Delta E$$:

$$E_a = \alpha \, \Delta E + \beta$$

where $$\alpha$$ and $$\beta$$ are constants specific to the reaction step.[^bep] The reaction rate follows the Arrhenius equation:[^arrhenius]

$$r \propto \exp\!\left(-\frac{E_a}{k_B T}\right)$$

Combining these: as adsorption energy becomes more negative (stronger binding), $$E_a$$ decreases for adsorption steps but increases for desorption steps. The overall rate is limited by the slowest step. On the strong-binding side, desorption is rate-limiting — the rate decreases as binding strengthens. On the weak-binding side, adsorption is rate-limiting — the rate decreases as binding weakens. The result is a volcano plot: reaction rate versus adsorption energy traces an inverted-V shape, with the optimum at the peak.

{% include figure.liquid loading="eager" path="assets/img/blog/ec_volcano_plot.svg" alt="Schematic volcano-shaped activity envelope between strong-binding and weak-binding limits." class="img-fluid rounded z-depth-1 mx-auto d-block" max-width="650px" zoomable=true caption="Schematic ORR volcano: activity versus oxygen adsorption energy, balancing strong- and weak-binding limitations. The metal coordinates are approximate teaching values, not digitized measurements or a quantitative ranking. Based on Nørskov et al. (2004), as discussed in Zitnick et al. (2020)." %}

The volcano plot is the central organizing principle of electrocatalysis. The ORR version traces back to the overpotential analysis of <span id="cite-norskov2004"></span>[Nørskov et al. (2004)](#ref-norskov2004), and the broader computational-design program is laid out in <span id="cite-norskov2009"></span>[Nørskov et al. (2009)](#ref-norskov2009).

## Scaling Relations and the Search Space

### When one binding energy is informative

The ORR involves multiple intermediates ($$*$$O, $$*$$OH, $$*$$OOH), each with its own binding energy. In principle, optimizing the catalyst requires tuning all of them independently. In practice, they are correlated.

The $$*$$OH and $$*$$OOH binding energies often follow an approximate linear relation within families of related adsorption sites, with an offset near 3.2 eV:

$$\Delta G_{*\text{OOH}} \approx \Delta G_{*\text{OH}} + 3.2 \;\text{eV}$$

This scaling relation arises because both $$*$$OH and $$*$$OOH bond to the surface through oxygen, so the catalyst surface "sees" similar binding chemistry. The hydrogen atoms point away and contribute little to the interaction.

The consequence is that a single descriptor, such as $$\Delta G_{*\text{OH}}$$, approximately locates a catalyst on the descriptor-based volcano, within the assumed reaction mechanism. This makes screening tractable despite the high-dimensional space of possible materials.

### How much voltage can we keep?

At standard conditions near room temperature, the reversible voltage of the hydrogen–oxygen cell is about 1.23 V. Take the hydrogen electrode as our zero. At zero cathode potential, the four reductions together release about $$4\times1.23=4.92$$ eV per oxygen molecule. Raising the cathode potential by one volt makes each one-electron reduction less favorable by one eV. That energy is available as electrical work.

Let $$g_i$$ denote the free energy *released* in step $$i$$ at zero potential. In the simple model where each step transfers one electron and the adsorption energies otherwise stay fixed, its free-energy change at potential $$U$$ is

$$
\Delta G_i(U)=-g_i+eU,
$$

where $$e$$ is the positive elementary charge. The largest potential at which all four steps are downhill or level is therefore $$U_L=\min_i g_i/e$$. We call it the *limiting potential*.

Since the four releases sum to 4.92 eV, their minimum can equal the average of 1.23 eV only if all four are equal. In that ideal case the two middle steps together would release 2.46 eV. Return to the four-step pathway through OOH. Those two steps start at OOH and end at OH, with the intermediate O canceling out.

{% include figure.liquid loading="eager" path="assets/img/blog/ec_scaling_relations.svg" alt="Illustrative linear relation between hydroxyl and hydroperoxyl adsorption energies, with a candidate below the trend." class="img-fluid rounded z-depth-1 mx-auto d-block" max-width="650px" zoomable=true caption="Schematic OH–OOH adsorption-energy correlation, not an activity heat map. The purple dashed line has an offset of 3.2 eV; the green star illustrates a smaller 2.46 eV gap. Metal coordinates are illustrative, not measured data. Moving off the line changes the descriptor trade-off but does not by itself establish an ideal catalyst. Based on Zitnick et al. (2020)." %}

For many related sites, the gap between OOH and OH is closer to **3.2 eV** under the usual water and hydrogen reference convention. Both attach through oxygen, so a change that stabilizes one often stabilizes the other. This empirical correlation is called a *scaling relation*.

Take 3.2 eV as exact for a moment. The first and last steps now have just $$4.92-3.20=1.72$$ eV to share. At least one releases at most 0.86 eV. Even with the best split, we lose at least $$1.23-0.86=0.37$$ V relative to the reversible voltage.

That number is a consequence of the assumed gap and pathway. It is easy to see what would invalidate it. If the two intermediates occupy chemically different sites, we need to check their energies separately. And even a site with the ideal gap could have an unfavorable O intermediate or a large activation barrier.

### The Constraint — and the Open Challenge

The scaling relation simplifies screening but also restricts the combinations of intermediate energies available within that site family. Designs with distinct binding sites or local environments can seek to change the relation. Whether that improves activity must be checked against the full mechanism, competing reactions, and stability; the empirical line is not a universal law.

### The Design Space

Even with the simplification to a single descriptor, the space of candidate catalyst configurations is vast:

- **~40 metals** can appear in a catalyst, in combinations of 1–3 elements (yielding over 10,000 compositions before considering ratios).
- Each composition can be cut along multiple crystal facets — (100), (110), (111), and others — exposing different surface arrangements.
- Each surface has multiple binding sites: an adsorbate can bond to 1 atom (atop), 2 atoms (bridge), or 3 atoms (hollow).
- **82 adsorbate molecules** are relevant intermediates in renewable-energy reactions.

{% include figure.liquid loading="eager" path="assets/img/blog/ec_catalyst_surface.png" alt="An adsorbate sits above surface atoms on a crystalline catalyst slab." class="img-fluid rounded z-depth-1" zoomable=true caption="3D rendering of a catalyst surface with adsorbate molecules (red and white atoms) bound at different sites on a close-packed metal surface (gray). The adsorbates are small compared to the surface — their binding energy depends on the local arrangement of surface atoms. Adapted from Zitnick et al. (2020)." %}

{% include figure.liquid loading="eager" path="assets/img/blog/ec_catalyst_types.png" alt="Atomic arrangements for single metals, alloys, intermetallics, overlayers, and high-entropy alloys." class="img-fluid rounded z-depth-1" zoomable=true caption="Types of catalyst materials in the OC20 search space. From left: pure metal, multi-metallic alloy, intermetallic compound (ordered), overlayer (thin film on bulk), and high-entropy alloy (5+ elements, disordered). Each type has different surface chemistry. Adapted from Zitnick et al. (2020)." %}

{% include figure.liquid loading="eager" path="assets/img/blog/ec_facets.svg" alt="A central atom has four nearest neighbors in a square layer and six in a triangular layer." class="img-fluid mx-auto d-block" zoomable=true caption="Top layers of two ideal face-centered cubic facets, drawn at the same nearest-neighbor spacing. Purple highlights the central atom and its nearest neighbors in the plane. Atoms below the surface are omitted." %}

{% include figure.liquid loading="eager" path="assets/img/blog/ec_sites.svg" alt="An oxygen atom sits above one atom, between two atoms, or over the center of a square of four atoms." class="img-fluid mx-auto d-block" zoomable=true caption="Three starting placements on the same square surface, seen at an angle. Lines mark the nearest surface atoms in each idealized geometry. The actual heights and preferred site depend on the material." %}

{% include figure.liquid loading="eager" path="assets/img/blog/ec_adsorbates.png" alt="Examples of oxygen-, carbon-, nitrogen-, and hydrogen-containing adsorbates." class="img-fluid rounded z-depth-1 mx-auto d-block" max-width="700px" zoomable=true caption="The 82 adsorbate molecules in the OC20 dataset, grouped by composition: O and H (top), small molecules with one carbon (C1), larger molecules with two or more carbons (C2), and nitrogen-containing molecules (N). These are intermediates of reactions relevant to renewable energy storage. Adapted from Zitnick et al. (2020)." %}

Combining these factors gives on the order of 1,000 candidate configurations per catalyst composition, and billions of total (composition, facet, site, adsorbate) combinations. Each evaluation requires a DFT relaxation, an $$O(n^3)$$ iterative simulation that takes hours to days. This is the search problem that motivates ML approaches to catalyst design.

A density functional theory (DFT) calculation gives us an energy and forces on the atoms. We move the atoms to lower the energy and repeat until the forces are small. This is a *relaxation*. Two starting placements may relax to the same structure, or they may settle in distinct local minima. A single relaxation tells us little about the minima we missed.

## Why Oxides Matter

The previous sections focused on the fuel-cell cathode (ORR) and used pure metals, especially platinum, as running examples. The other half of the hydrogen energy cycle is water splitting, where the bottleneck is a different reaction: the oxygen evolution reaction (OER).[^oer]

$$2\text{H}_2\text{O} \;\longrightarrow\; \text{O}_2 + 4\text{H}^+ + 4e^-$$

The OER is kinetically sluggish because it forms an O–O bond through four proton-coupled electron transfers, each with its own energy barrier. It is the primary source of efficiency loss in electrolyzers and the main target for catalyst improvement on the water-splitting side.

Metal oxides are the dominant catalyst class for the OER. The reason is stability: in PEM electrolyzers, water splitting operates under strongly acidic conditions with a proton-conducting membrane. Stability depends on both material and applied potential: many metals and oxides are unstable under these conditions. The best-known stable and active OER catalyst is iridium oxide (IrO$$_2$$) — but iridium is rarer and more expensive than platinum (Tran et al., 2023). Finding cheaper multi-component oxide catalysts that match IrO$$_2$$ in both activity and acid stability is a central goal of electrocatalysis research.

{% include figure.liquid loading="eager" path="assets/img/blog/ec_oer_workflow.svg" alt="Oxide screening workflow: choose a surface, enumerate terminations, place adsorbates, and relax structures." class="img-fluid rounded z-depth-1" zoomable=true caption="The OER catalyst discovery workflow. (a) Select a bulk oxide structure. (b) Enumerate surface terminations and identify the most stable one via surface Pourbaix diagrams. (c) Place adsorbate intermediates. (d) Relax the structure and compute adsorption energy. Termination and composition require particular care for oxides; even metal surfaces can reconstruct or change coverage under operating conditions. Adapted from Tran et al. (2023)." %}

### Why Oxides Are Harder Than Metals

Oxide electrocatalysts make at least five issues especially important compared with the ideal unreconstructed pure-metal surfaces considered above (Tran et al., 2023):

1. **Multiple polymorphs.** A given oxide composition (e.g., TiO$$_2$$) can crystallize in several distinct structures (rutile, anatase, brookite), each with different surface chemistry. All must be screened.
2. **Surface terminations.** Cutting a crystal along a given plane can expose different atomic layers. A rutile (110) surface has at least three possible terminations,[^termination] each presenting different atoms to the adsorbate. For an ideal unreconstructed elemental metal, the facet largely specifies the surface geometry; oxides also require a choice of chemical termination.
3. **Oxygen vacancies.** Surface oxygen atoms can be removed — by thermal treatment, electrochemical reduction, or solvent dissolution — leaving behind vacancy defects that serve as active sites. The number and arrangement of vacancies affects both activity and selectivity.
4. **Active site ambiguity.** It is often unclear which surface site is catalytically active, and multiple competing reaction mechanisms may operate simultaneously.
5. **Stronger electron correlation.** Standard DFT functionals (GGA) are less accurate for oxides because of strong electron–electron interactions in transition metal d-orbitals. Hubbard U corrections[^hubbardu] or more expensive hybrid functionals are needed.

{% include figure.liquid loading="eager" path="assets/img/blog/ec_oxide_terminations.png" alt="Three oxide-surface terminations with distinct exposed atoms and adsorption sites." class="img-fluid rounded z-depth-1 mx-auto d-block" max-width="700px" zoomable=true caption="Surface terminations of rutile (110). (a) Three possible terminations (T1, T2, T3) obtained by cutting at different depths. The dashed blue box marks the surface unit cell. (b) Labeled surface oxygen sites — removing any subset of these creates vacancy defects, each configuration with different catalytic properties. Adapted from Tran et al. (2023)." %}

### Adsorbate Binding on Oxides

On a metal surface, adsorbates bind to metal atoms at well-defined sites (atop, bridge, hollow). Oxides add a second class of binding interactions: adsorbates can bind to surface oxygen atoms rather than to metal atoms. This enables reactions that have no analogue on metals.

The Mars-van Krevelen (MvK) mechanism[^mvk] is the canonical example. In MvK, an incoming adsorbate reacts with a lattice oxygen atom on the surface, forming a new intermediate that desorbs and leaves behind an oxygen vacancy. The vacancy is later replenished by oxygen from the next adsorbate. The catalyst surface itself participates as a reactant, cycling between oxidized and reduced states.

{% include figure.liquid loading="eager" path="assets/img/blog/ec_oxide_adsorbates.jpg" alt="Adsorbate configurations on oxide surfaces, including upright and laterally displaced structures." class="img-fluid rounded z-depth-1" zoomable=true caption="Adsorbate placement strategies on oxide surfaces. Top row: adsorbates bind to undercoordinated surface metals at lattice oxygen positions (including vacancy sites). Bottom row: adsorbates bind to existing surface oxygen to form new intermediates — e.g., CO on surface O forms CO2, monatomic O on surface O forms a dimer. This second class uses the oxygen already present in the oxide surface. Adapted from Tran et al. (2023)." %}

---

## Beyond Ideal Surfaces

The picture so far, with volcano plots, scaling relations, and well-defined crystal facets, applies to idealized single-crystal surfaces in vacuum. Real electrocatalysts operate under conditions that break these simplifications.

### The Solid-Liquid Interface

Real electrocatalysis happens in liquid, not vacuum. The catalyst surface is immersed in an electrolyte, typically water with dissolved ions. This changes the physics in ways gas-phase models cannot capture (Shuaibi et al., 2025):

- **Solvent stabilization.** Water molecules form hydrogen bonds with adsorbed intermediates, shifting their binding energies. An intermediate that binds too weakly in vacuum may be stabilized enough by the solvent to become catalytically relevant.
- **The electrical double layer.** At an electrified interface, ions in the electrolyte rearrange to screen the surface charge, forming a structured layer whose properties govern charge transfer kinetics. The structure of this double layer depends on applied potential, ion concentration, and solvent identity.
- **Specific ion adsorption.** Ions from the electrolyte can adsorb directly on the catalyst surface, blocking active sites or modifying the local electronic environment.

The solvation energy captures these effects: it is the difference between a species' adsorption energy in the solvated environment and in vacuum. A catalyst that looks optimal in gas-phase DFT may perform differently once solvent shifts binding energies by tenths of an eV, comparable to the width of the volcano peak.

{% include figure.liquid loading="eager" path="assets/img/blog/ec_solid_liquid_overview.png" alt="Dataset and simulation workflow for molecular configurations at solid-liquid interfaces." class="img-fluid rounded z-depth-1" zoomable=true caption="The OC25 dataset models catalysis at solid-liquid interfaces: catalyst surfaces with explicit solvent molecules and ions, spanning 88 elements and multiple solvent types. Adapted from Shuaibi et al. (2025)." %}

### Compositional Complexity

The design space expands beyond pure metals and binary alloys.

**Heteroatom doping.** Introducing foreign atoms — nitrogen, sulfur, phosphorus, boron — into a host material modifies the electronic structure of nearby active sites. Nitrogen-doped carbon catalysts are a well-known example. Dopant concentration, spatial distribution, and the specific coordination environment all affect activity. Even for a single host material, this creates a large combinatorial space.

**High-entropy materials.** These contain five or more principal elements in near-equimolar ratios, as in high-entropy alloys (HEAs) or high-entropy oxides. The vast configurational space produces local electronic environments not achievable in simpler compositions. Properties emerge from collective interactions among elements (the "cocktail effect"), not from individual elemental contributions. This makes decomposition-based reasoning, such as "element A contributes property X," unreliable.

### Structural Disorder and Dynamic Surfaces

Many high-performing electrocatalysts lack long-range crystalline order. Amorphous metal oxides and hydroxides used for oxygen evolution have no single repeating unit cell. Instead, they present a distribution of local coordination environments, each with potentially different catalytic activity. Standard DFT assumes periodic boundary conditions and a well-defined slab; modeling amorphous surfaces requires large supercells or ensemble sampling to capture this structural diversity.

**Surface reconstruction under operating conditions** compounds the difficulty. Atoms migrate, oxidation states change, and the electrochemically active phase may differ from the as-synthesized material. Oxide surfaces are particularly prone to reconstruction: partial dissolution by the solvent creates vacancy defects, and applied potential can rearrange the surface. The structure being modeled is not necessarily the structure that catalyzes.

Oxides also exhibit magnetic polymorphism: the same crystal structure can have different magnetic configurations (ferromagnetic, antiferromagnetic, nonmagnetic), each with different surface energies and adsorption properties ([Tran et al., 2023](#ref-tran2023)).

In semiconducting oxides, charge self-compensation adds another failure mode. When vacancies or dopants perturb the electron count, the surface can thermodynamically prefer to reconstruct — breaking or forming bonds — rather than promote electrons into the conduction band. A vacancy on one side of a slab can trigger geometric rearrangement on the other side, an effect that is long-ranged and difficult to capture with local models.

### Scaling Relations on Complex Materials

The linear scaling relations that simplify catalyst screening on metals (the $$\Delta G_{*\text{OOH}} \approx \Delta G_{*\text{OH}} + 3.2 \;\text{eV}$$ relation from the Scaling Relations section) were established on close-packed metal surfaces with uniform binding sites. On oxide surfaces with diverse site types, the picture is noisier.

This matters for the 0.37 V calculation. Suppose we know how strongly a particular oxide binds OH. How precisely can we infer its OOH energy?

{% include figure.liquid loading="eager" path="assets/img/blog/ec_oxide_scaling.png" alt="Two scatter plots comparing adsorption energies across oxide surfaces and adsorbates." class="img-fluid rounded z-depth-1" zoomable=true caption="Each point compares two adsorption energies. Follow a narrow vertical strip in the OOH versus OH panel to see the range of OOH energies at similar OH energy. Red denotes oxides and blue denotes the metal comparison. Adapted from Tran et al. (2023)." %}

[Tran et al. (2023)](#ref-tran2023) find that adsorption-energy correlations persist in OC22, but with substantial scatter: the plotted OOH–OH relation has $$R^2$$ near 0.6. Two oxides with similar $$\Delta G_{*\text{OH}}$$ can therefore have meaningfully different $$\Delta G_{*\text{OOH}}$$. A single descriptor is a useful approximation to test, not a substitute for checking the other intermediates.

When scaling relations break down, the full multidimensional binding-energy space re-emerges. Each intermediate must be evaluated independently, and the tractable one-dimensional search becomes a high-dimensional optimization problem: a setting where surrogates may reduce the number of expensive calculations, provided their errors are controlled.

## Machine Learning for Catalyst Discovery

Return to the three placements on the square face. Suppose we can afford a DFT calculation for only one. A learned interatomic potential[^mlip] can predict energies and forces cheaply enough to relax all three first. We can then spend the DFT calculation on the most promising structure. AdsorbML applies this idea to much larger sets of initial placements (<span id="cite-lan2023"></span>[Lan et al., 2023](#ref-lan2023)).

This gives a more specific test of the model than its average energy error. If it shifts all three energies by the same amount, it still selects the same site. A smaller error concentrated on the best site can cause us to discard it. For this task we care about the energy of the best structure that survives selection.

In our group, CatFlow (<span id="cite-kim2026"></span>[Kim et al., 2026](#ref-kim2026)) tackles the preceding question of which structures to propose. It generates the slab and the adsorbed species together. The distinction is familiar from the drawing. A fourfold hollow is a natural proposal on the square face. The triangular face has a different set of hollows.

Finally, suppose the calculation confirms that the new surface binds OH more strongly. We can now give a precise answer to the opening question. If removing OH already limited the voltage, stabilizing it further makes that step worse. If forming OH was limiting, the same change can help until another step takes over. To decide between those cases, we need to know where the energy went in the rest of the cycle.

### Open Challenges

Several gaps remain between current ML capabilities and practical catalyst discovery:

- **Out-of-distribution generalization.** Models trained on OC20 (metals) transfer imperfectly to oxides (OC22) or solvated interfaces (OC25). Fine-tuning helps, but the chemical diversity of real catalyst spaces — high-entropy alloys, amorphous oxides, doped carbons — remains undersampled.
- **Long-range interactions.** Local message-passing GNNs struggle with the long-range electrostatics and magnetic interactions that dominate in semiconducting oxides (see Beyond Ideal Surfaces). Extending effective interaction ranges without prohibitive cost is an active research direction.
- **Beyond adsorption energy.** Current screening pipelines optimize a single thermodynamic descriptor. Real catalyst selection requires stability under operating conditions (Pourbaix analysis), synthesis feasibility, cost, and selectivity — none of which are captured by adsorption energy alone.

---

## References

- <span id="ref-zitnick2020"></span>Zitnick, C. L., Chanussot, L., Das, A., Goyal, S., Heras-Domingo, J., Ho, C., ... & Ulissi, Z. W. (2020). An introduction to electrocatalyst design using machine learning for renewable energy storage. [arXiv:2010.09435](https://arxiv.org/abs/2010.09435). <a href="#cite-zitnick2020" class="reversefootnote" role="doc-backlink">↩</a>
- <span id="ref-chanussot2021"></span>Chanussot, L., Das, A., Goyal, S., Lavril, T., Shuaibi, M., Riviere, M., ... & Zitnick, C. L. (2021). Open Catalyst 2020 (OC20) dataset and community challenges. *ACS Catalysis, 11*(10), 6059-6072. [DOI](https://doi.org/10.1021/acscatal.0c04525). <a href="#cite-chanussot2021" class="reversefootnote" role="doc-backlink">↩</a>
- <span id="ref-norskov2004"></span>Nørskov, J. K., Rossmeisl, J., Logadottir, A., Lindqvist, L., Kitchin, J. R., Bligaard, T. & Jónsson, H. (2004). Origin of the overpotential for oxygen reduction at a fuel-cell cathode. *J. Phys. Chem. B, 108*(46), 17886-17892. [DOI](https://doi.org/10.1021/jp047349j). <a href="#cite-norskov2004" class="reversefootnote" role="doc-backlink">↩</a>
- <span id="ref-norskov2009"></span>Nørskov, J. K., Bligaard, T., Rossmeisl, J. & Christensen, C. H. (2009). Towards the computational design of solid catalysts. *Nature Chemistry, 1*, 37-46. [DOI](https://doi.org/10.1038/nchem.121). <a href="#cite-norskov2009" class="reversefootnote" role="doc-backlink">↩</a>
- <span id="ref-tran2023"></span>Tran, R., Lan, J., Shuaibi, M., Wood, B. M., Goyal, S., Das, A., ... & Zitnick, C. L. (2023). The Open Catalyst 2022 (OC22) dataset and challenges for oxide electrocatalysts. *ACS Catalysis, 13*(5), 3066-3084. [DOI](https://doi.org/10.1021/acscatal.2c05426). <a href="#cite-tran2023" class="reversefootnote" role="doc-backlink">↩</a>
- <span id="ref-shuaibi2025"></span>Shuaibi, M., Choubisa, H., Engel, M., Wood, B. M., Musielewicz, J., Comer, B., ... & Zitnick, C. L. (2025). Open Catalyst 2025 (OC25): dataset and models for the solid-liquid interface. [arXiv:2509.17862](https://arxiv.org/abs/2509.17862). <a href="#cite-shuaibi2025" class="reversefootnote" role="doc-backlink">↩</a>
- <span id="ref-lan2023"></span>Lan, J., Palizhati, A., Shuaibi, M., Wood, B. M., Wander, B., Das, A., ... & Zitnick, C. L. (2023). AdsorbML: a leap in efficiency for adsorption energy calculations using generalizable machine learning potentials. *npj Computational Materials, 9*, 172. [DOI](https://doi.org/10.1038/s41524-023-01121-5). <a href="#cite-lan2023" class="reversefootnote" role="doc-backlink">↩</a>
- <span id="ref-kim2026"></span>Kim, M., Kim, N., Kim, H. & Ahn, S. (2026). CatFlow: co-generation of slab-adsorbate systems via flow matching. [arXiv:2602.05372](https://arxiv.org/abs/2602.05372). <a href="#cite-kim2026" class="reversefootnote" role="doc-backlink">↩</a>

---

[^catalyst]: A catalyst is a substance that increases the rate of a chemical reaction without being consumed. It works by lowering the energy barrier (activation energy) that reactants must overcome, providing an alternative reaction pathway. The catalyst participates in intermediate steps but is regenerated at the end.

[^adsenergy]: The adsorption energy (or binding energy) measures how strongly a molecule sticks to a surface. More negative values mean stronger binding. It is computed as the energy difference between the combined system (molecule on surface) and the separated components (clean surface + isolated molecule).

[^intermediate]: A reaction intermediate is a molecule that is produced in one step of a multi-step reaction and consumed in a subsequent step. It exists transiently on the catalyst surface. For the oxygen reduction reaction, the intermediates are $$*$$O and $$*$$OH, where $$*$$ denotes binding to the surface.

[^facet]: A crystal facet is the flat surface exposed when a crystal is cut along a specific plane. Different cuts expose different arrangements of atoms. Facets are labeled by Miller indices — e.g., (111), (110), (100) — which describe the orientation of the cutting plane relative to the crystal lattice.

[^bindingsite]: A binding site is a specific location on the catalyst surface where an adsorbate molecule can attach. On a close-packed metal surface, common sites include: atop (directly above one atom), bridge (between two atoms), and hollow (in the center of three atoms). Each site type produces a different adsorption energy.

[^adsorbate]: An adsorbate is a molecule or atom that has adhered to a surface. In electrocatalysis, adsorbates are the reaction intermediates sitting on the catalyst surface — for example, an oxygen atom ($$*$$O) or a hydroxyl group ($$*$$OH) bonded to a metal surface.

[^dftrelax]: A DFT relaxation (or geometry optimization) is an iterative simulation that finds the lowest-energy arrangement of atoms. Starting from an initial guess, each step computes quantum-mechanical forces on every atom using density functional theory (see [previous post](/blog/2026/quantum-chemistry-dft/)), then nudges the atoms downhill. This repeats for 50–400 steps until the forces converge to near zero.

[^duckcurve]: The "duck curve" refers to the shape of net electricity demand (demand minus solar generation) over a day: it dips at midday when solar peaks, then rises sharply in the evening. First identified by the California Independent System Operator (CAISO).

[^electrolysis]: Electrolysis is the process of using electrical energy to drive a non-spontaneous chemical reaction. In water electrolysis, an applied voltage splits water into hydrogen and oxygen: $$2\text{H}_2\text{O} \rightarrow 2\text{H}_2 + \text{O}_2$$.

[^fuelcell]: A fuel cell is an electrochemical device that converts chemical energy (from a fuel like hydrogen) directly into electrical energy, without combustion. Unlike a battery, it does not store energy internally — it produces electricity continuously as long as fuel is supplied.

[^heseff]: Zitnick et al. (2020) estimate HES round-trip efficiency at ~35% (AC to AC), compared to 70–80% for pumped hydro and 60–95% for batteries. The losses occur in both the electrolyzer (~70% efficient) and the fuel cell (~60% efficient): 0.7 × 0.6 ≈ 0.42, minus additional transmission and conversion losses.

[^electrocatalyst]: An electrocatalyst is a catalyst that operates at an electrode surface in an electrochemical cell. It accelerates reactions involving electron transfer — such as the splitting of water or the reduction of oxygen. The "electro-" prefix distinguishes it from catalysts for purely thermal or gas-phase reactions.

[^anodecathode]: The anode is the electrode where oxidation occurs (loss of electrons); the cathode is where reduction occurs (gain of electrons). A mnemonic: anode = away (electrons flow away from it).

[^electrolyte]: An electrolyte is a substance that conducts ions but not electrons. In a PEM fuel cell, the polymer membrane serves as the electrolyte — it allows protons (H$$^+$$) to pass through while forcing electrons to travel through the external circuit.

[^electrode]: An electrode is a conductor through which electric current enters or leaves an electrochemical cell. In a fuel cell, the two electrodes are the anode (fuel side) and cathode (oxygen side).

[^orr]: The oxygen reduction reaction (ORR) is the cathode half-reaction in a fuel cell: $$\text{O}_2 + 4\text{H}^+ + 4e^- \rightarrow 2\text{H}_2\text{O}$$. It is kinetically sluggish — the main source of efficiency loss in fuel cells — and the primary motivation for catalyst research.

[^ptreserves]: As of 2020. South Africa holds approximately 80% of known platinum reserves.

[^heterogeneous]: Heterogeneous catalysis means the catalyst and reactants are in different phases — typically a solid catalyst with gas- or liquid-phase reactants. This is in contrast to homogeneous catalysis, where catalyst and reactants are in the same phase (e.g., both dissolved in solution).

[^adsorption]: Adsorption is the adhesion of atoms or molecules to a surface (not to be confused with *absorption*, which is uptake into the bulk). In chemisorption, the adsorbate forms a chemical bond with the surface. In physisorption, the interaction is weaker (van der Waals forces only).

[^dissociative]: In a dissociative pathway, a molecule breaks apart as it adsorbs — e.g., O$$_2$$ splits into two separate O atoms on the surface. The alternative is an associative pathway, where the molecule adsorbs intact and breaks apart in a later step.

[^enthalpy]: Enthalpy ($$H$$) is the total heat content of a system at constant pressure: $$H = U + PV$$, where $$U$$ is internal energy, $$P$$ is pressure, and $$V$$ is volume. Changes in enthalpy ($$\Delta H$$) measure the heat released or absorbed by a reaction.

[^gibbs]: The Gibbs free energy ($$G = H - TS$$) determines the direction of spontaneous processes at constant temperature and pressure. A reaction with $$\Delta G < 0$$ is thermodynamically favorable (exergonic); $$\Delta G > 0$$ requires energy input (endergonic).

[^activationenergy]: The activation energy ($$E_a$$) is the minimum energy that reactants must have to undergo a reaction. Even thermodynamically favorable reactions ($$\Delta G < 0$$) may proceed slowly if the activation energy is high. A catalyst provides an alternative pathway with a lower $$E_a$$.

[^bep]: The BEP relation is an empirical observation: across a family of related catalysts, activation energy is linearly related to reaction energy. Proposed independently by Brønsted (1928) and Evans & Polanyi (1938). The slope $$\alpha$$ is typically between 0 and 1.

[^arrhenius]: The Arrhenius equation says that reaction rate increases exponentially as the activation energy decreases or temperature increases. $$k_B$$ is Boltzmann's constant. At room temperature ($$k_B T \approx 0.025$$ eV), even small changes in $$E_a$$ (tenths of an eV) cause large changes in rate.

[^oer]: The oxygen evolution reaction (OER) is the anode half-reaction in water splitting: $$2\text{H}_2\text{O} \rightarrow \text{O}_2 + 4\text{H}^+ + 4e^-$$. It is the reverse of the ORR and is kinetically even more demanding — forming the O–O bond requires coordinating four electron transfers.

[^termination]: A surface termination is the specific atomic layer exposed when a crystal is cut. On a binary oxide like TiO$$_2$$, cutting along the (110) plane can expose a Ti-rich, O-rich, or mixed layer depending on where the cut is made. Each termination has different catalytic properties.

[^hubbardu]: The Hubbard U correction adds an empirical on-site Coulomb repulsion to specific orbitals (usually transition metal d-orbitals) to compensate for the tendency of standard DFT functionals to over-delocalize electrons. Typical U values range from 3–6 eV depending on the metal.

[^mvk]: The Mars-van Krevelen (MvK) mechanism is a catalytic cycle in which lattice atoms from the catalyst surface participate directly in the reaction. An adsorbate reacts with a surface oxygen, the product desorbs (creating a vacancy), and the vacancy is replenished by oxygen from a subsequent reactant. Common in oxide and carbide catalysts.

[^mlip]: A machine learning interatomic potential (MLIP) is a model that predicts the potential energy surface of an atomic system — total energy as a function of atomic positions — learned from quantum-mechanical (typically DFT) training data. Once trained, it can compute energies and forces orders of magnitude faster than DFT, enabling rapid structure relaxation and molecular dynamics.

<style>
.footnote-tooltip {
  position: absolute;
  background: #263238;
  color: #fff;
  padding: 8px 12px;
  border-radius: 6px;
  font-size: 0.82em;
  line-height: 1.45;
  max-width: 360px;
  z-index: 1000;
  pointer-events: none;
  box-shadow: 0 2px 8px rgba(0,0,0,0.2);
  opacity: 0;
  transition: opacity 0.15s;
}
.footnote-tooltip.visible { opacity: 1; }
</style>

<script>
document.addEventListener('DOMContentLoaded', function() {
  var tooltip = document.createElement('div');
  tooltip.className = 'footnote-tooltip';
  document.body.appendChild(tooltip);

  document.querySelectorAll('a.footnote').forEach(function(link) {
    var fnId = link.getAttribute('href').substring(1);
    var fnLi = document.getElementById(fnId);
    if (!fnLi) return;

    // Get text content, strip the back-arrow
    var clone = fnLi.cloneNode(true);
    clone.querySelectorAll('.reversefootnote').forEach(function(el) { el.remove(); });
    var text = clone.textContent.trim();
    if (!text) return;

    link.addEventListener('mouseenter', function(e) {
      tooltip.textContent = text;
      tooltip.classList.add('visible');
      var rect = link.getBoundingClientRect();
      var tipW = tooltip.offsetWidth;
      var left = rect.left + rect.width / 2 - tipW / 2 + window.scrollX;
      if (left < 8) left = 8;
      if (left + tipW > window.innerWidth - 8) left = window.innerWidth - tipW - 8;
      tooltip.style.left = left + 'px';
      tooltip.style.top = (rect.top + window.scrollY - tooltip.offsetHeight - 6) + 'px';
    });

    link.addEventListener('mouseleave', function() {
      tooltip.classList.remove('visible');
    });
  });
});
</script>
