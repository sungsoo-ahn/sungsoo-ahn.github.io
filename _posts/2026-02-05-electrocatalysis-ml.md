---
layout: post
title: "Heterogeneous Electrocatalysis"
date: 2026-02-05
last_updated: 2026-12-31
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

In the previous posts, we discussed how to compute the energy of an atomic system using density functional theory (DFT) and how to approximate this computation using equivariant neural networks. In this post, I would like to discuss one application of these methods, namely the design of a catalyst[^catalyst] for a given chemical reaction.

A typical formulation of this problem is to find a material whose adsorption energy[^adsenergy] is close to a target value. There are two questions that naturally arise from this formulation. Why do we want the adsorption energy to be close to a particular value? Also, given this target value, how difficult is it to find such a material?

Regarding the first question, the catalyst should bind the reaction intermediates[^intermediate] sufficiently strongly while allowing the products to be released. This is known as the Sabatier principle. Under certain assumptions, we can use the empirical correlations among several adsorption energies to approximately characterize the activity of a catalyst using a single descriptor. Of course, this descriptor alone is insufficient to determine its selectivity, stability, or performance under operating conditions.

Regarding the second question, consider alloys consisting of one to three elements chosen from approximately 40 metals. Even for a fixed composition, we can consider different crystal facets,[^facet] each with multiple binding sites.[^bindingsite] If we also vary the ratios of the elements and consider 82 adsorbate[^adsorbate] molecules, exploring the entire space would require billions of simulations. This is the motivation behind the Open Catalyst 2020 (OC20) benchmark (<span id="cite-chanussot2021"></span>[Chanussot et al., 2021](#ref-chanussot2021)). Performing a DFT relaxation[^dftrelax] for a single configuration can take hours to days.

From an ML perspective, we can learn a surrogate model that predicts the adsorption energy given the atomic structure and use it to search for or generate promising candidates. To understand what we would like to predict and where its target value comes from, we need a concrete reaction. Let us therefore start from an application of electrocatalysis to renewable energy storage.

## The Energy Storage Problem

Where would we need such a catalyst? Renewable electricity from solar and wind is intermittent. Solar output peaks at midday, while demand often peaks in the evening, creating the mismatch known as the duck curve.[^duckcurve] Storage is one way to address this mismatch, alongside transmission, demand response, and other sources of flexibility.

{% include figure.liquid loading="eager" path="assets/img/blog/illustrations/ec_duck_curve.svg" alt="Demand peaks in the evening. Net demand dips near noon and climbs as renewable output falls." class="img-fluid rounded mx-auto d-block" width="100%" zoomable=true caption="Subtract wind and solar generation (shaded) from total demand to get the purple curve. In this California example, other sources must supply roughly twice as much power at the evening peak as at noon. Hourly values are approximate readings from the chart in Zitnick et al. (2020). <a href='/assets/img/blog/ec_duck_curve.png'>Original chart</a>." %}

How can we store the excess electricity at noon until the evening, or even for several days? The 2020 comparison in [Zitnick et al.](#ref-zitnick2020) illustrates the trade-offs below. Its efficiencies and cost estimates describe that study's assumptions, not a current market assessment:

- **Pumped-storage hydropower (PSH):** the study reports 70–80% round-trip efficiency. Suitable elevations, reservoirs, and siting constrain deployment.
- **Batteries:** the study uses a broad 60–95% efficiency range. The economic comparison depends on battery technology, storage duration, utilization, and installation cost.
- **Hydrogen energy storage (HES):** Use excess electricity to split water (electrolysis),[^electrolysis] store the hydrogen, and convert it back to electricity in a fuel cell[^fuelcell] when needed. Round-trip efficiency is lower (~35%), but hydrogen can be stored in bulk at low cost — underground caverns, pressurized tanks, or converted to methane for existing natural gas infrastructure.

Given that we lose approximately two-thirds of the input energy in this process,[^heseff] why would we consider HES? For long-duration storage, the cost of storing a large amount of hydrogen can be sufficiently low to compensate for the loss in efficiency. For example, [Zitnick et al. (2020)](#ref-zitnick2020) estimated a cost of 113 USD/MWh for HES, which was competitive with batteries for multi-day storage in their comparison.

How is this related to catalyst design? Both electrolyzers and fuel cells require electrocatalysts[^electrocatalyst] to achieve practical reaction rates. The choice of catalyst depends on the reaction and the operating conditions. For example, platinum is widely used in PEM fuel cells and at hydrogen electrodes, whereas iridium oxide is of particular interest for oxygen evolution in acidic PEM electrolyzers. In addition to the catalyst, the storage infrastructure and the other components of the system also contribute to the overall cost. The following figure shows how these parts fit together.

{% include figure.liquid loading="eager" path="assets/img/blog/illustrations/ec_energy_cycle.svg" alt="Electricity powers an electrolyzer. Hydrogen goes into storage and later supplies a fuel cell." class="img-fluid rounded mx-auto d-block" width="100%" zoomable=true caption="Follow 100 kWh of electricity through hydrogen storage. The electrolyzer splits water, the tank stores hydrogen, and the fuel cell converts it back to electricity. About 35 kWh returns to the grid at the round-trip efficiency assumed by Zitnick et al. (2020). Conversion to methane would require another step." %}

---

## Fuel Cells and Electrolyzers

Let us first look at the two devices involved in hydrogen energy storage. An electrolyzer converts electrical energy into chemical energy stored in hydrogen, and a fuel cell converts this energy back into electricity. Which reactions do we need to accelerate in each device?

A proton exchange membrane (PEM) fuel cell converts hydrogen and oxygen into electricity and water. It has three layers:

- **Anode:**[^anodecathode] Hydrogen gas arrives and is split into protons and electrons: $$\text{H}_2 \rightarrow 2\text{H}^+ + 2e^-$$.
- **Membrane:** A polymer electrolyte[^electrolyte] that conducts protons (H$$^+$$) but blocks electrons, forcing them through an external circuit — producing useful electrical current.
- **Cathode:** Oxygen combines with the protons and electrons to form water: $$\tfrac{1}{2}\text{O}_2 + 2\text{H}^+ + 2e^- \rightarrow \text{H}_2\text{O}$$.

An electrolyzer runs the same reactions in reverse: apply a voltage to split water into hydrogen and oxygen. Both devices need a catalyst at each electrode[^electrode] to make the reactions proceed fast enough to be practical.

{% include figure.liquid loading="eager" path="assets/img/blog/illustrations/ec_fuel_cell.svg" alt="Electrons go through an external load and protons cross the membrane. Both reach the oxygen electrode." class="img-fluid rounded mx-auto d-block" width="100%" zoomable=true caption="In a proton exchange membrane fuel cell, hydrogen splits at the anode. Electrons pass through the load while protons cross the membrane. At the cathode they combine with oxygen to produce water. Arrows show direction, not particle counts. Based on Zitnick et al. (2020)." %}

### The Platinum Problem

We already have a catalyst for these reactions. Why do we need to look for a new one? Here, I use the estimates reported in 2020 to illustrate the scale of the problem. The costs and reserve estimates refer to that period.

Platinum is the best-known catalyst for both the hydrogen oxidation reaction at the anode and the oxygen reduction reaction[^orr] at the cathode. As we will see below, it binds reactants strongly enough to catalyze the reaction, but weakly enough to release products. The problem is its cost and supply:

- Platinum accounts for over 40% of fuel cell capital costs when including the support structures needed for adequate power density ([Zitnick et al., 2020](#ref-zitnick2020)).
- To supply 35 TWh/day of electricity via HES would require ~2,000 metric tons of platinum, according to the same study. This is about 3% of the ~70,000 metric tons of known reserves it quotes,[^ptreserves] for a single application.
- A survey of automotive fuel cell experts found that 76% identified platinum cost as the primary barrier to reducing fuel cell costs.

Research suggests a 90% reduction in platinum loading may be achievable, and platinum-free catalysts are an active research area. Finding them requires searching a large materials space, where each candidate is expensive to evaluate.

---

## Electrocatalysis

What would a replacement for platinum have to do? In a fuel cell, the platinum is a solid, whereas hydrogen and oxygen arrive as gases. This is an example of **heterogeneous catalysis**,[^heterogeneous] which involves a reaction between a solid surface, the catalyst, and gas- or liquid-phase reactants. The catalyst is not consumed; it provides a surface where reactants can adsorb,[^adsorption] react, and desorb as products.

Since every step takes place on the surface, it is important how strongly the surface holds a molecule. In the following figure, we move a molecule toward the surface and plot its energy. The depth of the minimum tells us how much energy we need to pull the molecule off again. This is the adsorption energy from the introduction, and it is much larger when the molecule forms a chemical bond with the surface.

{% include figure.liquid loading="eager" path="assets/img/blog/illustrations/ec_adsorption_types.svg" alt="Two potential wells show a shallow minimum far from a surface and a deeper one closer to it." class="img-fluid rounded mx-auto d-block" width="100%" zoomable=true caption="The minimum of each curve gives the preferred separation in this schematic. A weak physical attraction (teal) gives a shallow well. A chemical bond (purple) gives a deeper one at shorter distance. The depth is measured from the separated state. Based on Zitnick et al. (2020)." %}

Suppose that we find a material that binds oxygen more strongly than platinum. Would this improve the performance of the fuel cell? To answer this question, we need to consider what happens to the adsorbed oxygen in the subsequent steps of the reaction.

### Two pathways for oxygen reduction

At the cathode of a fuel cell, oxygen is reduced to water. This is called the oxygen reduction reaction (ORR), which is typically more difficult to catalyze than the hydrogen oxidation reaction at the anode. Let us denote an unoccupied site on the surface by a star and first consider a pathway in which the O–O bond is preserved during the first electron transfer. For simplicity, we omit one proton and one electron consumed in each of the following steps.

$$
\begin{aligned}
*+\mathrm{O_2}&\longrightarrow *\mathrm{OOH}\\
*\mathrm{OOH}&\longrightarrow *\mathrm{O}+\mathrm{H_2O}\\
*\mathrm{O}&\longrightarrow *\mathrm{OH}\\
*\mathrm{OH}&\longrightarrow *+\mathrm{H_2O}.
\end{aligned}
$$

Note that the last step regenerates the unoccupied site. Summing the four equations, we can cancel all the intermediate species and recover the overall reaction $$\mathrm{O_2}+4\mathrm{H}^++4e^-\longrightarrow 2\mathrm{H_2O}$$. The surface does not appear in the overall reaction. What does this imply about the effect of changing the catalyst?

For example, suppose that we decrease the free energy of adsorbed OH by 0.2 eV while fixing the free energies of all the other states. The third step now releases an additional 0.2 eV, whereas the fourth step releases 0.2 eV less. In other words, stabilizing OH facilitates its formation at the expense of making its removal less favorable. The overall free energy change remains the same.

The order of the steps can also depend on the surface. Breaking the O–O bond is a difficult step, and on some surfaces it happens first, i.e., the O–O bond can break before the first proton transfer. The following dissociative pathway,[^dissociative] which we will use in the figures below, is written per oxygen atom, so we need two copies to account for a whole oxygen molecule.

$$\tfrac{1}{2}\text{O}_2 + * \;\longrightarrow\; *\text{O}$$

$$*\text{O} + \text{H}^+ + e^- \;\longrightarrow\; *\text{OH}$$

$$*\text{OH} + \text{H}^+ + e^- \;\longrightarrow\; \text{H}_2\text{O} + *$$

Each step involves an adsorbate ($$*$$O or $$*$$OH) bound to the catalyst surface. The reaction proceeds through these intermediate states, and the catalyst is regenerated at the end — the binding site $$*$$ is freed. The formation and the removal of OH are separate steps here as well, so stabilizing OH again helps the first at the expense of the second.

### Gibbs Free Energy and Reaction Barriers

In the above example, we compared the steps by the free energy they release. Why do we use the free energy rather than the energy computed by DFT? At a fixed temperature and pressure, the direction of a step also depends on the entropy. For example, a molecule loses much of its freedom to move when it leaves the gas and binds to the surface. The Gibbs free energy takes this into account:

$$G = \note{gray}{H}{enthalpy} \;-\; \note{indigo}{TS}{entropy}$$

where $$H$$ is enthalpy,[^enthalpy] $$T$$ is temperature, and $$S$$ is entropy.[^gibbs] A step with $$\Delta G < 0$$ is thermodynamically favorable, whereas a step with $$\Delta G > 0$$ requires energy input. In practice, we first compute an adsorption energy $$\Delta E$$ using DFT and then add a correction for the vibrations and the entropy of the adsorbate to obtain $$\Delta G$$. It is common to use the same correction for a given intermediate on every surface, in which case ranking the surfaces by $$\Delta E$$ or by $$\Delta G$$ gives the same result.

Even a favorable step can be slow, because the atoms first have to pass through an arrangement with a higher energy. The height of this barrier is called the activation energy.[^activationenergy] A catalyst provides an alternative pathway with lower barriers. It cannot change the total $$\Delta G$$ from the reactants to the products, since it is the same before and after the reaction. However, it can change the energies of the states in between. The following figure shows one step inside the pathway, where an oxygen molecule breaks apart on the surface.

{% include figure.liquid loading="eager" path="assets/img/blog/illustrations/ec_activation_energy.svg" alt="An oxygen molecule crosses a 0.62 eV barrier before reaching a state 1.50 eV below its starting energy." class="img-fluid rounded mx-auto d-block" width="100%" zoomable=true caption="The teal arrow measures the barrier to oxygen dissociation. The rose arrow measures the energy difference between the initial and final states. The final state is oxygen bound to the surface, so both arrows depend on the catalyst. Only the total from the free reactants to the free products is the same for every catalyst. Illustrative values based on Zitnick et al. (2020)." %}

Since catalysts differ only in the states between the two ends, we can screen them by the energies of these states. A commonly used quantity is the adsorption energy of an intermediate on the catalyst surface. If the binding is too weak, it is difficult to form the intermediate. On the other hand, if the binding is too strong, the intermediate may occupy the site and prevent further reactions, a phenomenon called catalyst poisoning. The following figure compares the dissociative pathway on two metals. Both start and end at the same free energy, but Ni binds the intermediates more strongly than Pt.

{% include figure.liquid loading="eager" path="assets/img/blog/illustrations/ec_gibbs_energy.svg" alt="Pt and Ni share the same endpoints. The adsorbed oxygen and hydroxyl states lie lower on Ni." class="img-fluid rounded mx-auto d-block" width="100%" zoomable=true caption="On Ni(111) the hydroxyl state sits just below the final state, so the last step goes uphill. On Pt(111) each step goes downhill. The zero is the initial state, and these illustrative levels include the remaining protons and electrons in each state. The connectors show no transition states. Based on Zitnick et al. (2020)." %}

---

## The Sabatier Principle

In the last figure, Ni holds the hydroxyl so strongly that its removal goes uphill. If a surface binds too weakly, it is the formation of the intermediates that becomes difficult. The best catalyst lies between the two, which is the principle we mentioned in the introduction:

> **The Sabatier principle.** The optimal catalyst binds reaction intermediates neither too strongly nor too weakly. Too strong, and products cannot desorb. Too weak, and reactants cannot adsorb. Maximum activity occurs at an intermediate binding strength.
{: .block-definition }

How strong is an intermediate binding strength? To find the optimum, we need to relate the binding strength to the reaction rate. The rate depends on the barriers between the states, whereas the adsorption energy only describes the states themselves. The Brønsted-Evans-Polanyi (BEP) relations connect the two: across a family of catalysts, the activation energy $$E_a$$ for a given elementary step is linearly related to the reaction energy $$\Delta E$$:

$$\note{amber}{E_a}{activation energy} = \alpha \, \note{gray}{\Delta E}{reaction energy} + \beta$$

where $$\alpha$$ and $$\beta$$ are constants specific to the reaction step.[^bep] A higher barrier makes the step slower. Its rate follows the Arrhenius equation:[^arrhenius]

$$r \propto \exp\!\left(-\frac{E_a}{k_B T}\right)$$

Now suppose that we lower the adsorption energy by a small amount $$\delta$$, i.e., increase the binding strength. The adsorption step ends at the bound state, so its reaction energy decreases by $$\delta$$. The desorption step starts from the bound state, so its reaction energy increases by $$\delta$$. Under the BEP relation, the activation energy therefore decreases for adsorption and increases for desorption. Since the overall rate is limited by the slower step in this simplified model, further increasing the binding strength eventually decreases the reaction rate.

What does this look like in a plot? Taking the logarithm of the Arrhenius equation, we obtain $$\ln r = -E_a/k_BT$$ up to a constant. The logarithm of the rate is thus linear in the adsorption energy for each step, with slopes of opposite signs. Taking the slower step at each point gives the characteristic inverted V shape called a *volcano plot*. In the animation, we start from a surface that binds strongly and weaken the binding step by step.

{% include animation.liquid path="assets/img/blog/ec_volcano.webp" still="assets/img/blog/ec_volcano-still.webp" alt="Left: an energy curve with a barrier into a bound state and a barrier out of it. As the bound state rises, the first barrier grows and the second one shrinks. Right: a dot traces an inverted V, first up the line of the removal step and then down the line of the binding step." caption="(a) Energy along the two steps. The bound state (purple) moves up as the binding becomes weaker. The bars are the barriers for binding (teal) and for removal (rose). (b) The logarithm of the rate of each step (dashed). The bar hanging from zero is the larger of the two barriers, and its lower end traces the rate of the slower step. The curves are schematic. The model follows Nørskov et al. (2004) and Zitnick et al. (2020)." %}

When the bound state is low, the rose barrier is the larger one, since the intermediate has to climb out of a deep well. Raising the bound state shrinks this barrier and makes the overall reaction faster. At the same time, the teal barrier grows. The two are equal at the peak. From there on, forming the intermediate is the slower step, and the rate decreases again. Real catalysts fall below the two lines, which only give an upper limit.

This gives us a target value for the adsorption energy, namely the location of the maximum in the volcano plot. For the ORR, this analysis is closely related to the calculation of the *overpotential*, i.e., the voltage lost because of the catalyst, by <span id="cite-norskov2004"></span>[Nørskov et al. (2004)](#ref-norskov2004). See also <span id="cite-norskov2009"></span>[Nørskov et al. (2009)](#ref-norskov2009) for a more general discussion of computational catalyst design.

## Scaling Relations and the Search Space

### When one binding energy is informative

In the above discussion, we assumed that we could characterize a catalyst by a single adsorption energy. However, even for the ORR, we have at least three intermediates (\*O, \*OH, and \*OOH). Why would knowing the adsorption energy of one intermediate be informative about the others?

To compare different intermediates, we need to measure their free energies from a common zero. In the figure for Pt and Ni, the zero was the initial state. Here, it is more convenient to use the final product, i.e., liquid water and an empty site. For example, we define $$\Delta G_{*\text{OH}}$$ as the free energy required to form $$*$$OH from water by removing one proton and one electron, and $$\Delta G_{*\text{OOH}}$$ similarly.

$$
\begin{aligned}
*+\mathrm{H_2O}&\longrightarrow *\mathrm{OH}+\mathrm{H}^++e^- &&(\Delta G_{*\text{OH}})\\
*+2\mathrm{H_2O}&\longrightarrow *\mathrm{OOH}+3\mathrm{H}^++3e^- &&(\Delta G_{*\text{OOH}})
\end{aligned}
$$

We also need to choose the free energy of a proton and an electron. We set it to half the free energy of a hydrogen molecule, which corresponds to an electrode at the potential of the hydrogen electrode. The resulting values are typically positive because water is very stable, and a smaller value still means stronger binding. For example, in the same figure, $$*$$OH on Pt lies $$2.46-1.6=0.86$$ eV above water.

With this definition, the free energies of $$*$$OH and $$*$$OOH often follow an approximate linear relation within families of related adsorption sites, with an offset near 3.2 eV:

$$\Delta G_{*\text{OOH}} \approx \Delta G_{*\text{OH}} + \note{purple}{3.2 \;\text{eV}}{offset}$$

This empirical correlation is called a *scaling relation*. It arises because both $$*$$OH and $$*$$OOH bond to the surface through oxygen, so the catalyst surface "sees" similar binding chemistry. The rest of each molecule points away from the surface and contributes little to the interaction. If we change the surface such that it binds one of them more strongly, it therefore binds the other more strongly by a similar amount.

The consequence is that a single descriptor, such as $$\Delta G_{*\text{OH}}$$, also gives us an estimate of the others. This requires a similar relation for $$*$$O, which is typically less accurate. If both hold, we can approximately locate a catalyst on the volcano from a single number, within the assumed reaction mechanism. This makes screening tractable despite the high-dimensional space of possible materials.

### How much voltage can we keep?

From the perspective of screening, the correlation is useful since we can reduce the dimensionality of the search problem. However, the same correlation imposes a constraint on the activity we can achieve. To see this, let us relate the free energy changes of the four steps to the voltage of a fuel cell.

At standard conditions near room temperature, the reversible voltage of the hydrogen–oxygen cell is about 1.23 V. This is the largest voltage we could obtain without any losses. Let us denote the potential of the cathode relative to the hydrogen electrode by $$U$$. If we assume that the hydrogen side has no losses, $$U$$ is the voltage of the fuel cell. At $$U=0$$, the four reductions together release about $$4\times1.23=4.92$$ eV per oxygen molecule, and none of this energy is used.

What changes when we ask for a voltage $$U$$? Each step takes one electron from the cathode. Since an electron has a negative charge, its energy decreases by $$eU$$ when we raise the potential, so the step starts from a lower state and releases $$eU$$ less. This energy is not lost. It is the work that the electron performs in the external circuit on its way to the cathode. We would therefore like $$U$$ to be as large as possible, but the more energy we take out, the less remains to drive the reaction forward.

Let $$g_i$$ denote the free energy *released* in step $$i$$ at zero potential. In the simple model where each step transfers one electron and the adsorption energies otherwise stay fixed, its free-energy change at potential $$U$$ is

$$
\Delta G_i(U)=\note{gray}{-g_i}{released} + \note{amber}{eU}{cost of the voltage},
$$

where $$e$$ is the positive elementary charge. The largest potential at which all four steps are downhill or level is therefore $$U_L=\min_i g_i/e$$. We call it the *limiting potential*.

Since the four releases sum to 4.92 eV, their minimum can equal the average of 1.23 eV only if all four are equal. To see whether this is possible, let us express the releases using the free energies of the intermediates. The pathway through OOH starts 4.92 eV above water, and the four steps lead down to zero.

$$
\begin{aligned}
g_1 &= 4.92\,\text{eV} - \Delta G_{*\text{OOH}}\\
g_2 + g_3 &= \Delta G_{*\text{OOH}} - \Delta G_{*\text{OH}}\\
g_4 &= \Delta G_{*\text{OH}}
\end{aligned}
$$

We combined the two middle steps because the intermediate O cancels out in their sum. In the ideal case, they would release $$2\times1.23=2.46$$ eV together. Is this compatible with the scaling relation?

It is not, since the scaling relation puts this gap closer to **3.2 eV**. A change that stabilizes OH usually stabilizes OOH by the same amount, so changing the binding strength moves both states together and does not close the gap.

How much voltage does this cost? Take 3.2 eV as exact for a moment. The first and last steps now have just $$4.92-3.20=1.72$$ eV to share. At least one releases at most 0.86 eV. Even with the best split, we lose at least $$1.23-0.86=0.37$$ V relative to the reversible voltage. This loss is the overpotential mentioned above.

We can also answer our first question, i.e., why the adsorption energy should be close to a particular value. Under the scaling relation, $$g_1 = 1.72\,\text{eV} - \Delta G_{*\text{OH}}$$ and $$g_4 = \Delta G_{*\text{OH}}$$. Hence, the limiting potential satisfies

$$eU_L \leq \min\bigl(\note{rose}{\Delta G_{*\text{OH}}}{last step},\; \note{teal}{1.72\,\text{eV} - \Delta G_{*\text{OH}}}{first step}\bigr).$$

To see how the two terms compete, think of the 4.92 eV as a bar and of the gap between OH and OOH as a rod of length 3.2 eV inside it. Changing the catalyst slides the rod up and down, but it does not change its length.

{% include animation.liquid path="assets/img/blog/ec_rod.webp" still="assets/img/blog/ec_rod-still.webp" alt="A bar of height 4.92 eV contains a rod of length 3.20 eV. As the rod slides up, the last step below it grows and the first step above it shrinks. The shorter of the two traces an inverted V with its peak at 0.86 eV. Then the rod shrinks to 2.46 eV and the peak rises to 1.23 eV." caption="The free energies of the four states, measured from water. The rod (purple) is the gap between \(*\)OH and \(*\)OOH. The energy below it is released in the last step (rose), and the energy above it in the first step (teal). The shorter end limits the voltage, and the plot on the right traces it as the rod slides. At the end, we shorten the rod to the ideal 2.46 eV." %}

The two ends always share the remaining 1.72 eV, so what one end gains, the other one loses. The shorter end is longest when the rod sits in the middle and leaves 0.86 eV on both sides. This is again an inverted V, with its peak at $$\Delta G_{*\text{OH}} = 0.86$$ eV. Only a shorter rod could raise the peak. With a gap of 2.46 eV, both ends would release 1.23 eV, and the 0.37 V would no longer be lost.

The peak is the value we were looking for. If OH is bound more strongly than this, it is difficult to remove, and if it is bound more weakly, the first step releases too little. Platinum, with 0.86 eV in the figure for Pt and Ni, lies close to the peak. Note that we did not use any barriers here. A step that goes uphill by some amount has a barrier of at least that amount, so $$U_L$$ tells us up to which voltage we can hope for a fast reaction.

Note that the 0.37 V bound depends on both the assumed pathway and the gap between the binding free energies of OH and OOH. For example, if the two intermediates bind to chemically different sites, we need to evaluate the two energies separately. Even if we achieve the ideal gap, the energy of adsorbed O or a large activation barrier may still limit the reaction.

### Can we break the scaling relation?

Since the scaling relation is empirical, we may be able to modify it by introducing distinct binding sites or changing their local chemical environments. To determine whether such a modification actually improves the catalyst, we would need to consider the entire reaction mechanism, competing reactions, and the stability of the material.

### The Design Space

We now have a target value for the descriptor. How difficult is it to find a material that achieves it? Even with the simplification to a single descriptor, the space of candidate catalyst configurations is vast:

- **~40 metals** can appear in a catalyst, in combinations of 1–3 elements (yielding over 10,000 compositions before considering ratios).
- Each composition can be cut along multiple crystal facets — (100), (110), (111), and others — exposing different surface arrangements.
- Each surface has multiple binding sites: an adsorbate can bond to 1 atom (atop), 2 atoms (bridge), or the 3 or 4 atoms around a gap (hollow), depending on the facet.
- **82 adsorbate molecules** are relevant intermediates in renewable-energy reactions.

Let us look at each of these factors. The following figure shows OH groups bound to a metal surface. The adsorbate only touches a few atoms, so what matters is the local arrangement around them.

{% include figure.liquid loading="eager" path="assets/img/blog/illustrations/ec_catalyst_surface.svg" alt="Three OH groups sit on a staggered array of metal atoms." class="img-fluid rounded mx-auto d-block" width="100%" zoomable=true caption="An oxygen atom (rose) connects each OH group to the metal surface. The smaller white sphere is hydrogen. The local arrangement of metal atoms affects binding. This schematic illustrates the scale of a surface site in Zitnick et al. (2020)." %}

Which atoms does the adsorbate see? This depends on how the elements are arranged, even if the overall composition is the same.

{% include figure.liquid loading="eager" path="assets/img/blog/illustrations/ec_catalyst_types.svg" alt="Five arrangements show a pure metal, a mixed alloy, an ordered alloy, a surface overlayer and a five-element mixture." class="img-fluid rounded mx-auto d-block" width="100%" zoomable=true caption="Each color represents one element. Compare the two alloys in the top row, then look at the overlayer, where only the outermost row changes composition. The five-element example illustrates the additional local environments possible in a high-entropy alloy. Schematic after Zitnick et al. (2020)." %}

It also depends on how we cut the crystal. For the same metal, one cut exposes a square arrangement of atoms and another cut a triangular one.

{% include figure.liquid loading="eager" path="assets/img/blog/ec_facets.svg" alt="A central atom has four nearest neighbors in a square layer and six in a triangular layer." class="img-fluid mx-auto d-block" zoomable=true caption="Top layers of two ideal face-centered cubic facets, drawn at the same nearest-neighbor spacing. Purple highlights the central atom and its nearest neighbors in the plane. Atoms below the surface are omitted." %}

On a given facet, we can place the adsorbate at different sites. The following three placements differ in the number of metal atoms the oxygen atom is bonded to.

{% include figure.liquid loading="eager" path="assets/img/blog/ec_sites.svg" alt="An oxygen atom sits above one atom, between two atoms, or over the center of a square of four atoms." class="img-fluid mx-auto d-block" zoomable=true caption="Three starting placements on the same square surface, seen at an angle. Lines mark the nearest surface atoms in each idealized geometry. On a triangular facet, the hollow site would have three neighbors instead of four. The actual heights and preferred site depend on the material." %}

Finally, we need to repeat this for every intermediate of the reaction we are interested in.

{% include figure.liquid loading="eager" path="assets/img/blog/illustrations/ec_adsorbates.svg" alt="Eight examples of oxygen, hydrogen, carbon and nitrogen groups shown by their atomic skeletons." class="img-fluid rounded mx-auto d-block" width="100%" zoomable=true caption="A few examples from the chemical families considered in OC20. Lines indicate connectivity only. Hydrogen atoms on carbon and nitrogen, bond orders and surface attachments are omitted. The complete set contains 82 adsorbates (Zitnick et al., 2020). <a href='/assets/img/blog/ec_adsorbates.png'>See all 82 structures</a>." %}

What does it take to evaluate one of these configurations? A density functional theory (DFT) calculation gives us an energy and forces on the atoms. We move the atoms to lower the energy and repeat until the forces are small. This is a *relaxation*. Two starting placements may relax to the same structure, or they may settle in distinct local minima. A single relaxation tells us little about the minima we missed.

Combining the facets, sites, and adsorbates gives on the order of 1,000 candidate configurations per catalyst ([Zitnick et al., 2020](#ref-zitnick2020)). With 10,700 combinations of up to three metals, this amounts to about ten million configurations. Since the elements can also be mixed in different ratios and arrangements, there are millions of possible catalysts, and hence billions of configurations. Each evaluation requires a DFT relaxation, whose cost per step grows as $$O(n^3)$$ with the number of electrons $$n$$, and which takes hours to days. This is the search problem that motivates ML approaches to catalyst design.

## Why Oxides Matter

So far, we have focused on the oxygen reduction reaction at the cathode of a fuel cell, using platinum as an example. When we consider the reverse process of splitting water in an electrolyzer, one of the main difficulties is to catalyze the oxygen evolution reaction (OER).[^oer]

$$2\text{H}_2\text{O} \;\longrightarrow\; \text{O}_2 + 4\text{H}^+ + 4e^-$$

This is the reverse of the four-step pathway we considered above, so we now have to climb the same staircase. An applied potential $$U$$ helps each step by $$eU$$. Going from $$*$$OH to $$*$$OOH still costs about 3.2 eV in two steps, so at least one of them costs 1.6 eV. We therefore need at least 1.6 V instead of 1.23 V, i.e., the same scaling relation again costs us 0.37 V. The OER is the primary source of efficiency loss in electrolyzers and the main target for catalyst improvement on the water-splitting side.

Can we use the same metals to catalyze this reaction? At such a high potential, most metals are oxidized or dissolve. Metal oxides are therefore the dominant catalyst class for the OER. However, not every oxide is stable enough. In PEM electrolyzers, water splitting operates under strongly acidic conditions with a proton-conducting membrane. Stability depends on both material and applied potential, and many metals and oxides are unstable under these conditions. The best-known stable and active OER catalyst is iridium oxide (IrO$$_2$$) — but iridium is rarer and more expensive than platinum (Tran et al., 2023). Finding cheaper multi-component oxide catalysts that match IrO$$_2$$ in both activity and acid stability is a central goal of electrocatalysis research.

Can we screen oxides in the same way as metals? We can still place an intermediate on the surface and compute its adsorption energy. However, we first need to know which atoms are exposed, since this depends on the conditions in the electrolyzer. To answer this question, we can use a *surface Pourbaix diagram*, a map that shows which surface has the lowest free energy at each pH and potential.

{% include figure.liquid loading="eager" path="assets/img/blog/illustrations/ec_oer_workflow.svg" alt="An oxide slab is cut so that oxygen atoms and bare metal atoms are exposed. An OH group is placed above a bare metal atom and moves closer during relaxation." class="img-fluid rounded mx-auto d-block" width="100%" zoomable=true caption="For oxygen evolution, start with the bulk oxide and compare terminations at the pH and potential of interest using a surface Pourbaix diagram. In this schematic, the selected surface exposes both oxygen (rose) and bare metal (purple). Place an intermediate on the bare metal, relax the atoms and compute its adsorption energy. Even metal surfaces can reconstruct. Based on Tran et al. (2023)." %}

### Why Oxides Are Harder Than Metals

Choosing the exposed surface is only one of the complications. Oxide electrocatalysts make at least five issues especially important compared with the ideal unreconstructed pure-metal surfaces considered above (Tran et al., 2023):

1. **Multiple polymorphs.** A given oxide composition (e.g., TiO$$_2$$) can crystallize in several distinct structures (rutile, anatase, brookite), each with different surface chemistry. All must be screened.
2. **Surface terminations.** Cutting a crystal along a given plane can expose different atomic layers. A rutile (110) surface has at least three possible terminations,[^termination] each presenting different atoms to the adsorbate. For an ideal unreconstructed elemental metal, the facet largely specifies the surface geometry; oxides also require a choice of chemical termination.
3. **Oxygen vacancies.** Surface oxygen atoms can be removed — by thermal treatment, electrochemical reduction, or solvent dissolution — leaving behind vacancy defects that serve as active sites. The number and arrangement of vacancies affects both activity and selectivity.
4. **Active site ambiguity.** It is often unclear which surface site is catalytically active, and multiple competing reaction mechanisms may operate simultaneously.
5. **Stronger electron correlation.** Standard DFT functionals (GGA) are less accurate for oxides because of strong electron–electron interactions in transition metal d-orbitals. Hubbard U corrections[^hubbardu] or more expensive hybrid functionals are needed.

The following figure illustrates the second and the third issue.

{% include figure.liquid loading="eager" path="assets/img/blog/illustrations/ec_oxide_terminations.svg" alt="The same stack ends in metal or oxygen. A dashed circle marks one missing surface oxygen." class="img-fluid rounded mx-auto d-block" width="100%" zoomable=true caption="Changing the cut changes which atoms are exposed. Removing one oxygen from the middle example creates the vacancy on the right. These are schematic layers, not crystallographic coordinates. The original rutile (110) view shows three cuts and the surface unit cell (Tran et al., 2023). <a href='/assets/img/blog/ec_oxide_terminations.png'>Rutile structure and vacancy sites</a>." %}

### Adsorbate Binding on Oxides

On a metal surface, adsorbates bind to metal atoms at well-defined sites (atop, bridge, hollow). As the above figure suggests, oxides expose oxygen atoms as well. This adds a second class of binding interactions: adsorbates can bind to surface oxygen atoms rather than to metal atoms. This enables reactions that have no analogue on metals.

The Mars-van Krevelen (MvK) mechanism[^mvk] is the canonical example. In MvK, an incoming adsorbate reacts with a lattice oxygen atom on the surface, forming a new intermediate that desorbs and leaves behind an oxygen vacancy. The vacancy is later replenished by oxygen from the next adsorbate. The catalyst surface itself participates as a reactant, cycling between oxidized and reduced states.

{% include figure.liquid loading="eager" path="assets/img/blog/illustrations/ec_oxide_adsorbates.svg" alt="An incoming oxygen binds directly to exposed metal on the left and to lattice oxygen on the right." class="img-fluid rounded mx-auto d-block" width="100%" zoomable=true caption="Gold marks the incoming oxygen. In the OH group on the left it binds at an exposed metal site. On the right it pairs with a lattice oxygen (rose). Surface oxygen can also react with CO to form CO₂. Schematic based on Tran et al. (2023). <a href='/assets/img/blog/ec_oxide_adsorbates.jpg'>Original placement examples</a>." %}

---

## Beyond Ideal Surfaces

In deriving the volcano plot and the scaling relations, we considered an idealized surface with a well-defined crystal facet. How well does a calculation for such a surface in vacuum represent the system we are interested in?

### The Solid-Liquid Interface

In an electrochemical cell, the surface is typically in contact with an electrolyte, e.g., water containing dissolved ions. Accounting for this environment introduces several additional considerations (Shuaibi et al., 2025).

- **Solvent stabilization.** Water molecules form hydrogen bonds with adsorbed intermediates, shifting their binding energies. An intermediate that binds too weakly in vacuum may be stabilized enough by the solvent to become catalytically relevant.
- **The electrical double layer.** At an electrified interface, ions in the electrolyte rearrange to screen the surface charge, forming a structured layer whose properties govern charge transfer kinetics. The structure of this double layer depends on applied potential, ion concentration, and solvent identity.
- **Specific ion adsorption.** Ions from the electrolyte can adsorb directly on the catalyst surface, blocking active sites or modifying the local electronic environment.

How large are these effects? We can summarize them by the solvation energy, which is the difference between a species' adsorption energy in the solvated environment and in vacuum. A catalyst that looks optimal in gas-phase DFT may perform differently once solvent shifts binding energies by tenths of an eV, comparable to the width of the volcano peak.

{% include figure.liquid loading="eager" path="assets/img/blog/illustrations/ec_solid_liquid_overview.svg" alt="An OH group on a metal slab is shown in vacuum and surrounded by water and ions." class="img-fluid rounded mx-auto d-block" width="100%" zoomable=true caption="The same adsorbate now has water molecules and ions as neighbors. Their positions influence its energy even when the slab stays fixed. This schematic shows one solvent. OC25 covers multiple solvents and 88 elements (Shuaibi et al., 2025). <a href='/assets/img/blog/ec_solid_liquid_overview.png'>OC25 dataset overview</a>." %}

### Compositional Complexity

When we estimated the size of the search space, we considered alloys of up to three metals. In practice, there are other ways to modify the composition of a catalyst.

**Heteroatom doping.** Introducing foreign atoms — nitrogen, sulfur, phosphorus, boron — into a host material modifies the electronic structure of nearby active sites. Nitrogen-doped carbon catalysts are a well-known example. Dopant concentration, spatial distribution, and the specific coordination environment all affect activity. Even for a single host material, this creates a large combinatorial space.

**High-entropy materials.** These contain five or more principal elements in near-equimolar ratios, as in high-entropy alloys (HEAs) or high-entropy oxides. The vast configurational space produces local electronic environments not achievable in simpler compositions. Properties emerge from collective interactions among elements (the "cocktail effect"), not from individual elemental contributions. This makes decomposition-based reasoning, such as "element A contributes property X," unreliable.

### Structural Disorder and Dynamic Surfaces

So far, we have assumed that the atoms of the surface are arranged periodically and stay where they are. However, many high-performing electrocatalysts lack long-range crystalline order. Amorphous metal oxides and hydroxides used for oxygen evolution have no single repeating unit cell. Instead, they present a distribution of local coordination environments, each with potentially different catalytic activity. Standard DFT assumes periodic boundary conditions and a well-defined slab; modeling amorphous surfaces requires large supercells or ensemble sampling to capture this structural diversity.

**Surface reconstruction under operating conditions** compounds the difficulty. Atoms migrate, oxidation states change, and the electrochemically active phase may differ from the as-synthesized material. Oxide surfaces are particularly prone to reconstruction: partial dissolution by the solvent creates vacancy defects, and applied potential can rearrange the surface. The structure being modeled is not necessarily the structure that catalyzes.

Even if we knew the position of every atom, the energy of an oxide would not be fully specified, since it also depends on the magnetic state. Oxides exhibit magnetic polymorphism: the same crystal structure can have different magnetic configurations (ferromagnetic, antiferromagnetic, nonmagnetic), each with different surface energies and adsorption properties ([Tran et al., 2023](#ref-tran2023)).

Can we at least describe a defect by its immediate surroundings? In semiconducting oxides, this can fail because of charge self-compensation. When vacancies or dopants perturb the electron count, the surface can thermodynamically prefer to reconstruct — breaking or forming bonds — rather than promote electrons into the conduction band. A vacancy on one side of a slab can trigger geometric rearrangement on the other side, an effect that is long-ranged and difficult to capture with local models.

### Scaling Relations on Complex Materials

With so many surfaces to consider, we would like to evaluate as few intermediates as possible on each of them. A single descriptor would be sufficient if the scaling relations also held for oxides. However, the linear scaling relations that simplify catalyst screening on metals (the $$\Delta G_{*\text{OOH}} \approx \Delta G_{*\text{OH}} + 3.2 \;\text{eV}$$ relation from the Scaling Relations section) were established on close-packed metal surfaces with uniform binding sites. On oxide surfaces with diverse site types, the picture is noisier.

This matters for the 0.37 V calculation. Suppose we know how strongly a particular oxide binds OH. How precisely can we infer its OOH energy?

{% include figure.liquid loading="eager" path="assets/img/blog/illustrations/ec_oxide_scaling.svg" alt="Mean absolute errors for metals and oxides are 0.19 and 0.50 eV for OOH, and 0.33 and 0.82 eV for O." class="img-fluid rounded mx-auto d-block" width="100%" zoomable=true caption="How much error remains when we use OH to predict another adsorption energy? The linear fits miss by more on oxides in both comparisons. Bars show the mean absolute errors reported in the plots of Tran et al. (2023). <a href='/assets/img/blog/ec_oxide_scaling.png'>Original scatter plots and fits</a>." %}

[Tran et al. (2023)](#ref-tran2023) find that adsorption-energy correlations persist in OC22, but with substantial scatter: the plotted OOH–OH relation has $$R^2$$ near 0.6. Two oxides with similar $$\Delta G_{*\text{OH}}$$ can therefore have meaningfully different $$\Delta G_{*\text{OOH}}$$. To put this into perspective, the mean error of 0.5 eV for OOH corresponds to an uncertainty larger than the 0.37 V loss we would like to reduce. A single descriptor is a useful approximation to test, not a substitute for checking the other intermediates.

When scaling relations break down, the full multidimensional binding-energy space re-emerges. Each intermediate must be evaluated independently, and the tractable one-dimensional search becomes a high-dimensional optimization problem: a setting where surrogates may reduce the number of expensive calculations, provided their errors are controlled.

## Machine Learning for Catalyst Discovery

How can a surrogate reduce the number of DFT calculations? Let us revisit the three initial placements of an adsorbate on the square facet. Suppose that we can afford to perform a DFT calculation for only one of them. How should we select the initial configuration? We can first use a machine learning interatomic potential[^mlip] to predict the energies and forces required to relax all three configurations and then run DFT on the most promising one. AdsorbML (<span id="cite-lan2023"></span>[Lan et al., 2023](#ref-lan2023)) applies this idea to a much larger set of initial configurations.

Interestingly, a model with a lower mean absolute error in predicting the energy may perform worse on this task. For example, adding the same constant to all three energies does not affect the ranking at all, whereas a small error for the most stable configuration may cause us to discard it. For this application, we are interested in the DFT energy of the best configuration among the selected candidates.

A related question is how to generate the candidate configurations in the first place. In our work on CatFlow (<span id="cite-kim2026"></span>[Kim et al., 2026](#ref-kim2026)), we considered the joint generation of the catalyst slab and the adsorbed species. The two belong together because the possible adsorption sites themselves depend on the surface structure, e.g., the fourfold hollow site on the square facet and the threefold hollow sites on the triangular facet.

The energy of the most stable configuration tells us how strongly a material binds an intermediate. Does finding a material that binds it more strongly imply that we have found a better catalyst? In our OH example, stabilizing OH can increase the limiting potential if the formation of OH is the limiting step, up to the point where another step becomes limiting. If the removal of OH is already limiting, the same modification decreases the limiting potential. Hence, the target of the ML problem depends on the reaction mechanism we assume.

### Open Challenges

The methods above address the search itself. Several gaps remain between current ML capabilities and practical catalyst discovery:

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

[^adsenergy]: The adsorption energy (or binding energy) measures how strongly a molecule sticks to a surface. More negative values mean stronger binding. It is computed as the energy difference between the combined system (molecule on surface) and the separated components (clean surface + isolated molecule). When we discuss the voltage, we will instead measure free energies from liquid water, and these values are usually positive.

[^intermediate]: A reaction intermediate is a molecule that is produced in one step of a multi-step reaction and consumed in a subsequent step. It exists transiently on the catalyst surface. For the oxygen reduction reaction, the intermediates include $$*$$OOH, $$*$$O, and $$*$$OH, where $$*$$ denotes binding to the surface.

[^facet]: A crystal facet is the flat surface exposed when a crystal is cut along a specific plane. Different cuts expose different arrangements of atoms. Facets are labeled by Miller indices — e.g., (111), (110), (100) — which describe the orientation of the cutting plane relative to the crystal lattice.

[^bindingsite]: A binding site is a specific location on the catalyst surface where an adsorbate molecule can attach. On a close-packed metal surface, common sites include: atop (directly above one atom), bridge (between two atoms), and hollow (over a gap between three or four atoms). Each site type produces a different adsorption energy.

[^adsorbate]: An adsorbate is a molecule or atom that has adhered to a surface. In electrocatalysis, adsorbates are the reaction intermediates sitting on the catalyst surface — for example, an oxygen atom ($$*$$O) or a hydroxyl group ($$*$$OH) bonded to a metal surface.

[^dftrelax]: A DFT relaxation (or geometry optimization) is an iterative simulation that moves the atoms downhill in energy to a nearby local minimum. Starting from an initial guess, each step computes quantum-mechanical forces on every atom using density functional theory (see [previous post](/blog/2026/quantum-chemistry-dft/)), then nudges the atoms in the direction of the forces. This repeats for 50–400 steps until the forces converge to near zero.

[^duckcurve]: The "duck curve" refers to the shape of net electricity demand (demand minus solar generation) over a day: it dips at midday when solar peaks, then rises sharply in the evening. First identified by the California Independent System Operator (CAISO).

[^electrolysis]: Electrolysis is the process of using electrical energy to drive a non-spontaneous chemical reaction. In water electrolysis, an applied voltage splits water into hydrogen and oxygen: $$2\text{H}_2\text{O} \rightarrow 2\text{H}_2 + \text{O}_2$$.

[^fuelcell]: A fuel cell is an electrochemical device that converts chemical energy (from a fuel like hydrogen) directly into electrical energy, without combustion. Unlike a battery, it does not store energy internally — it produces electricity continuously as long as fuel is supplied.

[^heseff]: Zitnick et al. (2020) estimate HES round-trip efficiency at ~35% (AC to AC), compared to 70–80% for pumped hydro and 60–95% for batteries. The losses occur in both the electrolyzer (~70% efficient) and the fuel cell (~60% efficient): 0.7 × 0.6 ≈ 0.42, minus additional transmission and conversion losses.

[^electrocatalyst]: An electrocatalyst is a catalyst that operates at an electrode surface in an electrochemical cell. It accelerates reactions involving electron transfer — such as the splitting of water or the reduction of oxygen. The "electro-" prefix distinguishes it from catalysts for purely thermal or gas-phase reactions.

[^anodecathode]: The anode is the electrode where oxidation occurs (loss of electrons); the cathode is where reduction occurs (gain of electrons). A mnemonic: anode = away (electrons flow away from it).

[^electrolyte]: An electrolyte is a substance that conducts ions but not electrons. In a PEM fuel cell, the polymer membrane serves as the electrolyte — it allows protons (H$$^+$$) to pass through while forcing electrons to travel through the external circuit.

[^electrode]: An electrode is a conductor through which electric current enters or leaves an electrochemical cell. In a fuel cell, the two electrodes are the anode (fuel side) and cathode (oxygen side).

[^orr]: The oxygen reduction reaction (ORR) is the cathode half-reaction in a fuel cell: $$\text{O}_2 + 4\text{H}^+ + 4e^- \rightarrow 2\text{H}_2\text{O}$$. It is kinetically sluggish — the main source of efficiency loss in fuel cells — and the primary motivation for catalyst research.

[^ptreserves]: Both numbers are taken from Zitnick et al. (2020). Reserves are often reported for all platinum-group metals together, so the amount of platinum alone may be smaller.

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
