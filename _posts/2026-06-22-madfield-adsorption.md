---
layout: post
title: "MADField: Multi-fidelity Amortized Density Field for Adsorption in Nanoporous Materials"
date: 2026-06-22
last_updated: 2026-12-30
description: "How much methane can a porous crystal deliver? From two density predictions to a ranking of 270,583 frameworks."
post_type: research
selected: true
authors: ["Yoonho Kim", "Seongsu Kim", "Sungsoo Ahn", "Honghui Kim"]
categories: [materials-science]
tags: [adsorption, materials, grand-canonical-monte-carlo, classical-density-functional-theory, multi-fidelity]
toc:
  sidebar: left
related_posts: false
published: true
---

<p style="color: #666; font-size: 0.9em; margin-bottom: 1.5em;">
  <em>Note: For background on gas adsorption, GCMC, and classical DFT, see our earlier <a href="/blog/2026/adsorption-gcmc-classical-dft/">adsorption tutorial</a>.</em>
</p>

## How much methane comes back out?

Suppose we fill a tank with a porous solid and pressurize it with methane. Gas accumulates in the pores. When we lower the pressure, some methane stays behind. A material that holds more gas in the full tank can deliver less of it.

{% include figure.liquid loading="eager" path="assets/img/blog/madfield_delivery.svg" alt="The same pore holds twelve green molecules at high pressure and four at low pressure." class="img-fluid mx-auto d-block" zoomable=true caption="An illustrative pore at two pressures. Twelve molecules enter an initially empty pore and four remain after discharge, so eight are delivered. The counts are invented for the example." %}

In our [MADField paper](https://arxiv.org/abs/2606.21284), we studied metal–organic frameworks (MOFs), porous crystals in which metal centers are connected by organic linkers. At 298 K we compared methane uptake at 65 bar and 5.8 bar. The difference is the **working capacity** over that pressure range.

Imagine a second pore of the same volume that holds fifteen molecules at high pressure and nine at low pressure. It wins by three when full and loses by two when we count what comes out. A screening model has to get both ends of the pressure range right.

## How large is the search?

Adsorption is the process by which gas molecules accumulate inside the pores of a porous solid. The solid that holds the gas is the **adsorbent**; the gas it holds is the **adsorbate**. Methane inside a porous crystal, or carbon dioxide pulled from flue gas, are both adsorption.

Researchers have explored zeolites, metal–organic frameworks (MOFs), covalent organic frameworks (COFs), and amorphous carbons for gas storage and separation. The 2025 Nobel Prize in Chemistry, awarded to Robson, Kitagawa, and Yaghi for the design and synthesis of MOFs (<span id="cite-nobel2025"></span>[Nobel Prize in Chemistry, 2025](#ref-nobel2025)), reflects how central this class of materials has become.

These porous materials span an enormous space — hundreds of thousands synthesized, and millions more proposed computationally (<span id="cite-wilmer2012"></span>[Wilmer et al., 2012](#ref-wilmer2012)) — but a large candidate count does not tell us which structures meet an application's requirements. Screening must identify useful candidates within an affordable evaluation budget.

{% include figure.liquid loading="eager" path="assets/img/blog/madfield_csd_mofs.svg" alt="Annual additions and cumulative MOF entries in the Cambridge Structural Database through 2025." class="img-fluid rounded z-depth-1" zoomable=true caption="<strong>MOFs deposited in the Cambridge Structural Database.</strong> The number of MOF crystal structures in the CSD has grown from a few hundred in the 1980s to about 137,000 by 2025. And that is only the synthesized space — before the millions more proposed computationally — which is what makes finding the best adsorbent a needle-in-a-haystack search. Data: the CSD MOF subset, counted by deposition year (CSD 2026.1)." %}

## Two predictions per framework

The ARC-MOF database (<span id="cite-burner2023"></span>[Burner et al., 2023](#ref-burner2023)) gave us 270,583 frameworks to rank. Even with just two pressures, that means 541,166 evaluations. How much of the calculation can we reuse from one material to the next?

Grand canonical Monte Carlo (GCMC) samples arrangements of molecules at equilibrium under a chosen force field (<span id="cite-adams1975"></span>[Adams, 1975](#ref-adams1975), <span id="cite-dubbeldam2016"></span>[Dubbeldam et al., 2016](#ref-dubbeldam2016)). Averaging the molecule count gives the uptake. We can also divide the pore into small boxes and average the count in each box. Dividing by the box volume gives a spatial number density.

Classical density functional theory (cDFT) approaches the same quantity from the other direction. It varies a trial density to minimize a thermodynamic functional (<span id="cite-evans1979"></span>[Evans, 1979](#ref-evans1979)). The approximation in that functional can introduce systematic errors even after the iterations converge.

<div class="row justify-content-center align-items-end my-4">
  <div class="col-md-6 col-12 mb-3 mb-md-0 text-center">
    <img class="img-fluid rounded z-depth-1" src="{{ '/assets/img/blog/madfield_gcmc.gif' | relative_url }}" alt="GCMC sampling animation">
    <p class="mt-2 mb-0"><strong>GCMC</strong></p>
    <p class="text-muted" style="font-size: 0.85em;">Molecules build up and move, then coarse-grain into the density field. Millions of steps.</p>
  </div>
  <div class="col-md-6 col-12 mb-3 mb-md-0 text-center">
    <img class="img-fluid rounded z-depth-1" src="{{ '/assets/img/blog/madfield_cdft.gif' | relative_url }}" alt="cDFT iteration animation">
    <p class="mt-2 mb-0"><strong>cDFT</strong></p>
    <p class="text-muted" style="font-size: 0.85em;">Propose a new density to minimize the free-energy functional. Tens–hundreds of iterations.</p>
  </div>
</div>

Even at five GPU-minutes per cDFT calculation, 100,000 materials at a single pressure would take about 347 GPU-days. A second pressure doubles that cost.

The two calculations have different costs and different sources of error, but both can supply a density field. We trained MADField to predict that field given a framework, a gas, a temperature and a pressure. The cost of learning from many simulations up front is shared across subsequent predictions. This is what we mean by *amortized* in the name.

{% include figure.liquid loading="eager" path="assets/img/blog/illustrations/madfield_density_map.svg" alt="A pore, methane and conditions enter a network that predicts a spatial density grid." class="img-fluid rounded mx-auto d-block" width="100%" zoomable=true caption="MADField estimates the equilibrium methane density in a single inference call, about 0.1 seconds in our reported setup. Darker cells indicate higher number density. The field is schematic and illustrates the output units. Our simulation references come from iterative calculations. <a href='/assets/img/blog/madfield_rho.png'>Original prediction example</a>." %}

## Why predict thousands of numbers to get one?

Write $$\rho_P(\mathbf r)$$ for the predicted number of molecules per cubic ångström at position $$\mathbf r$$ and pressure $$P$$, keeping the temperature fixed. Integrating over the unit cell gives the mean count,

$$
N(P)=\int_{\mathcal V}\rho_P(\mathbf r)\,d\mathbf r.
$$

The units matter. A probability density normalized to one would tell us where a molecule tends to sit while throwing away how many molecules are there. In the toy pore, doubling every local count would leave that normalized picture unchanged.

This distinction also matters when comparing density predictors (<span id="cite-sun2024"></span>[Sun & Siepmann, 2024](#ref-sun2024), [Burner et al., 2026](#ref-burner2026)). A predictor of a normalized field needs a separate estimate of uptake to recover the count. A model that takes uptake as an input already assumes we have solved that part of the problem.

Subtracting the two integrals gives a useful way to see where the working capacity comes from,

$$
\Delta N=\int_{\mathcal V}
[\rho_{65}(\mathbf r)-\rho_{5.8}(\mathbf r)]\,d\mathbf r.
$$

A region that stays full at both pressures contributes little, even if it is the brightest spot in both density plots. To compare cells of different sizes, we divide the delivered count by the cell volume and convert the count to gas volume at the benchmark reference conditions.

We tested whether the extra supervision helped by keeping the network backbone and replacing its density output with a direct prediction of uptake. In this comparison the scalar model had **7.2 times the mean absolute uptake error** of the density model.

A good integral can still hide a poor spatial prediction. An overestimate near one wall can cancel an underestimate near the opposite wall. The next figure compares the fields before integration.

{% include figure.liquid loading="eager" path="assets/img/blog/madfield_density.png" alt="Reference densities and spatial prediction errors for a MOF and an amorphous carbon across three models." class="img-fluid rounded z-depth-1" zoomable=true caption="<strong>Predicted CH₄ density fields and their error.</strong> Columns: the framework, the cDFT reference density (gray), and the per-voxel error of MADField, DeepAPD, and SorbIIT (red marks larger error); rows are an in-distribution QMOF and an out-of-distribution amorphous carbon. MADField stays near-white in both — Tanimoto similarity T near 1 — while the baselines accumulate visible error, especially on the unseen material. Adapted from our paper." %}

MADField predicts the density field itself accurately, not just its integral. The mean Tanimoto similarity to the reference density is **0.996** (cDFT) and **0.965** (GCMC) across MOFs — versus **0.943** and **0.891** for the strongest density baseline, DeepAPD (<span id="cite-burner2026"></span>[Burner et al., 2026](#ref-burner2026)) — and on unseen amorphous carbons the margin widens to **0.885** against **0.492**.

### Using the prediction to initialize a solver

Beyond replacing simulation, MADField can also speed it up. Because it predicts an unnormalized density in physical units, that prediction is a ready-made starting guess for the cDFT fixed-point solver: warm-starting from it cuts solver iterations by **2.0×** and recovers convergence in **42%** of cases that fail from the standard initialization.

The solver still checks convergence against its original equations. Starting closer to a solution can save iterations even when the application requires a converged cDFT result.

## Learning from two simulation methods

We could generate many more training examples with cDFT than with GCMC. We first trained on 280,000 cDFT calculations covering 4,000 MOFs and nine adsorbates. We then fine-tuned that model on a GCMC dataset 14.7 times smaller. We call the two models MADField-cDFT and MADField-GCMC.

{% include figure.liquid loading="eager" path="assets/img/blog/illustrations/madfield_training.svg" alt="Weights learned from 280,000 cDFT calculations initialize fine-tuning with a smaller GCMC dataset." class="img-fluid rounded mx-auto d-block" width="100%" zoomable=true caption="We transfer model weights from the broad cDFT training set to a GCMC dataset 14.7 times smaller. Both stages predict the same physical quantity. The grids illustrate the type of supervision and do not show measured errors. Based on our MADField paper. <a href='/assets/img/blog/madfield_multifidelity.png'>Original training diagram</a>." %}

The distinction is easiest to see by asking two different questions. First, how close are the predicted working capacities to the GCMC values across the database? In the plots below, each point represents one framework. A point above the diagonal means we predicted too much deliverable methane.

{% include figure.liquid loading="eager" path="assets/img/blog/madfield_parity.png" alt="Three parity plots compare predicted and GCMC-reference methane working capacities." class="img-fluid rounded z-depth-1" zoomable=true caption="<strong>Working capacity accuracy across models.</strong> Predicted versus GCMC-reference working capacity over all 270,583 frameworks; the dashed line is \(y=x\) and each panel's MAE is in cm³/cm³. MADField-GCMC tracks the reference most tightly (MAE 4.1), but MADField-cDFT — trained on the approximate cDFT data alone — is already second (6.2), ahead of the strongest learned baseline, Uni-MOF (13.0). Adapted from our paper." %}

Second, which materials would we send for further simulation? This is where the small region near the top of the ranking matters far more than the crowded center of the plot.

## Finding 167 materials among 270,583

Only 167 frameworks meet the benchmark threshold of 200 cm³ of deliverable methane per cm³ of material. Suppose we can afford to check 4,716 candidates. A uniformly random selection would contain about $$4716\times167/270583\approx2.9$$ targets on average. Starting at the top of the MADField-GCMC ranking recovers **95% of the 167 targets** within the same budget.

{% include figure.liquid loading="eager" path="assets/img/blog/madfield_screening.png" alt="Recall versus frameworks screened and average precision versus inference time for methane working-capacity ranking." class="img-fluid rounded z-depth-1" zoomable=true caption="Read the left panel at a fixed number of frameworks checked to compare recall. The right panel compares average precision with inference time. The timings exclude training and label generation. Adapted from our MADField paper." %}

In our timing comparison, inference per material was about 250,000 times faster than the GCMC reference. That comparison excludes generating training labels and fitting the model. MADField-GCMC achieved 56 times the average precision of the strongest learned baseline.[^baselines]

The last few targets are expensive. In [Figure 5 of the paper](https://arxiv.org/html/2606.21284v1#S4.F6), reaching all 167 takes 16,759 checks. That is more than three times the budget for 95% recall.

Average precision summarizes how early the targets appear by averaging the precision at each target's rank.[^ap] Fine-tuning raised it from 0.068 to 0.557. That improvement is easy to miss if we look only at the change in mean absolute working-capacity error, from 6.2 to 4.1 cm³/cm³.

## What carries over to another material?

A new MOF can still resemble the structures used for training. An amorphous carbon lacks their repeating crystal order. To see how the models handle that change, we can repeat the prediction at many pressures and plot the resulting uptake curve, or *isotherm*.

{% include figure.liquid loading="eager" path="assets/img/blog/madfield_isotherms.png" alt="Methane isotherms compare model predictions with reference values for a MOF and an amorphous carbon." class="img-fluid rounded z-depth-1" zoomable=true caption="<strong>Representative CH₄ isotherms (uptake vs. pressure).</strong> For both an in-distribution QMOF and an out-of-distribution amorphous carbon, MADField (red) tracks the cDFT reference (circles) across the full pressure range, while the uptake baselines drift off. Adapted from our paper." %}

MADField generalizes to materials it never saw during training. On in-distribution MOFs every model does reasonably well — MADField tracks the reference isotherm (uptake versus pressure at a fixed temperature) most closely, but strong baselines such as Uni-MOF (<span id="cite-wang2024"></span>[Wang et al., 2024](#ref-wang2024)) stay near it too. The distinction is distribution shift, not simply whether a structure was withheld from training. On material classes absent from training: for disordered solids like amorphous carbons (<span id="cite-thyagarajan2020"></span>[Thyagarajan & Sholl, 2020](#ref-thyagarajan2020)) — along with polymers of intrinsic microporosity (PIMs), hyper-cross-linked polymers, and kerogens[^kerogen] — MADField still follows the reference closely, while the evaluated baselines have larger errors.

We also trained on GCMC alone. Removing cDFT pretraining hurt performance most on material classes absent from fine-tuning. The comparison helps separate the benefit of broad coverage during pretraining from the gain in fidelity when we switch to GCMC.

These curves compare predictions with a simulation reference. The screening results likewise concern single-component adsorption under the assumptions of the benchmark. A mixture introduces competition for the same pore space, and agreement with a force field leaves experimental accuracy open.

For a storage application, the two points on the curve still have a simple interpretation. An error that shifts the whole curve up by the same amount cancels in the difference. An error at just the lower pressure can reverse the ranking even when the high-pressure prediction is exact.

## References

- Y. Kim, S. Kim, S. Ahn, H. Kim. (2026). MADField: Multi-fidelity Amortized Density Field for Adsorption in Nanoporous Materials. [arXiv:2606.21284](https://arxiv.org/abs/2606.21284).
- <span id="ref-burner2023"></span>Burner, J., et al. (2023). ARC-MOF: A Diverse Database of Metal-Organic Frameworks with DFT-Derived Partial Charges and Descriptors for Enhanced Machine Learning Predictions. *Chemistry of Materials*. <a href="#cite-burner2023" class="reversefootnote" role="doc-backlink">↩</a>
- <span id="ref-burner2026"></span>Burner, J., Marchand, O., Cicciarella, R., Gibaldi, M. & Woo, T. K. (2026). Rapid prediction of single-site adsorbate probability distributions in metal–organic frameworks using graph neural networks (DeepAPD). *Digital Discovery*. <a href="#cite-burner2026" class="reversefootnote" role="doc-backlink">↩</a>
- <span id="ref-sun2024"></span>Sun, Y. & Siepmann, J. I. (2024). Understanding and predicting the spatially resolved adsorption properties of nanoporous materials (SorbIIT). *Journal of Chemical Theory and Computation*, 20. <a href="#cite-sun2024" class="reversefootnote" role="doc-backlink">↩</a>
- <span id="ref-wang2024"></span>Wang, J., et al. (2024). A comprehensive transformer-based approach for high-accuracy gas adsorption predictions in metal–organic frameworks (Uni-MOF). *Nature Communications*, 15. <a href="#cite-wang2024" class="reversefootnote" role="doc-backlink">↩</a>
- <span id="ref-kang2023"></span>Kang, Y., Park, H., Smit, B. & Kim, J. (2023). A multi-modal pre-training transformer for universal transfer learning in metal–organic frameworks (MOFTransformer). *Nature Machine Intelligence*, 5. <a href="#cite-kang2023" class="reversefootnote" role="doc-backlink">↩</a>
- <span id="ref-cui2023"></span>Cui, J., et al. (2023). Direct prediction of gas adsorption via spatial atom interaction learning (DeepSorption). *Nature Communications*, 14. <a href="#cite-cui2023" class="reversefootnote" role="doc-backlink">↩</a>
- <span id="ref-sarikas2024"></span>Sarikas, A. P., Gkagkas, K. & Froudakis, G. E. (2024). Gas adsorption meets deep learning: voxelizing the potential energy surface of metal–organic frameworks (RetNet). *Scientific Reports*, 14. <a href="#cite-sarikas2024" class="reversefootnote" role="doc-backlink">↩</a>
- <span id="ref-lin2025"></span>Lin, E., Zhong, Y., Chen, G. & Deng, S. (2025). Unified physio-thermodynamic descriptors via learned CO₂ adsorption properties in metal–organic frameworks (IsothermNet). *npj Computational Materials*, 11. <a href="#cite-lin2025" class="reversefootnote" role="doc-backlink">↩</a>
- <span id="ref-evans1979"></span>Evans, R. (1979). The nature of the liquid-vapour interface and other topics in the statistical mechanics of non-uniform, classical fluids. *Advances in Physics*, 28(2):143–200. <a href="#cite-evans1979" class="reversefootnote" role="doc-backlink">↩</a>
- <span id="ref-thyagarajan2020"></span>Thyagarajan, R. & Sholl, D. S. (2020). A Database of Porous Rigid Amorphous Materials. *Chemistry of Materials*. <a href="#cite-thyagarajan2020" class="reversefootnote" role="doc-backlink">↩</a>
- <span id="ref-nobel2025"></span>The Royal Swedish Academy of Sciences. (2025). The Nobel Prize in Chemistry 2025 — Susumu Kitagawa, Richard Robson, Omar M. Yaghi. [NobelPrize.org](https://www.nobelprize.org/prizes/chemistry/2025/). <a href="#cite-nobel2025" class="reversefootnote" role="doc-backlink">↩</a>
- <span id="ref-wilmer2012"></span>Wilmer, C. E., et al. (2012). Large-scale screening of hypothetical metal–organic frameworks. *Nature Chemistry*, 4. <a href="#cite-wilmer2012" class="reversefootnote" role="doc-backlink">↩</a>
- <span id="ref-adams1975"></span>Adams, D. J. (1975). Grand canonical ensemble Monte Carlo for a Lennard-Jones fluid. *Molecular Physics*, 29. <a href="#cite-adams1975" class="reversefootnote" role="doc-backlink">↩</a>
- <span id="ref-dubbeldam2016"></span>Dubbeldam, D., Calero, S., Ellis, D. E. & Snurr, R. Q. (2016). RASPA: molecular simulation software for adsorption and diffusion in flexible nanoporous materials. *Molecular Simulation*, 42. <a href="#cite-dubbeldam2016" class="reversefootnote" role="doc-backlink">↩</a>
- Rosen, J., et al. (2021). Machine learning the quantum-chemical properties of metal–organic frameworks for accelerated materials discovery (QMOF). *Matter*.

---

[^ap]: Average precision summarizes precision at the ranks where positives are retrieved, weighted by the associated increases in recall. It is a stepwise summary of the precision–recall curve, not necessarily its trapezoidal area.

[^kerogen]: Kerogen is the disordered, insoluble organic matter dispersed in sedimentary rock — the precursor to oil and gas, and a natural microporous adsorbent whose pore structure differs sharply from a crystalline MOF.
[^baselines]: Learned uptake baselines: Uni-MOF ([Wang et al., 2024](#ref-wang2024)), MOFTransformer (<span id="cite-kang2023"></span>[Kang et al., 2023](#ref-kang2023)), DeepSorption (<span id="cite-cui2023"></span>[Cui et al., 2023](#ref-cui2023)), RetNet (<span id="cite-sarikas2024"></span>[Sarikas et al., 2024](#ref-sarikas2024)), and IsothermNet (<span id="cite-lin2025"></span>[Lin et al., 2025](#ref-lin2025)); density-field baselines: DeepAPD ([Burner et al., 2026](#ref-burner2026)) and SorbIIT ([Sun & Siepmann, 2024](#ref-sun2024)).
