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

The two calculations have different costs and different sources of error, but both can supply a density field. We trained MADField to predict that field given a framework, a gas, a temperature and a pressure. The cost of learning from many simulations up front is shared across subsequent predictions. This is what we mean by *amortized* in the name.

{% include figure.liquid loading="eager" path="assets/img/blog/madfield_rho.png" alt="A neural network produces a spatial methane-density prediction in one inference call." class="img-fluid rounded z-depth-1" zoomable=true caption="MADField predicts the converged equilibrium CH₄ density directly — the same field GCMC and cDFT reach by iterating, but in a single ~0.1 s inference call in the reported setup. This is a learned approximation to the simulation reference, not an exact converged solve. Reconstructed from our paper visualizations." %}

## Why predict thousands of numbers to get one?

Write $$\rho_P(\mathbf r)$$ for the predicted number of molecules per cubic ångström at position $$\mathbf r$$ and pressure $$P$$, keeping the temperature fixed. Integrating over the unit cell gives the mean count,

$$
N(P)=\int_{\mathcal V}\rho_P(\mathbf r)\,d\mathbf r.
$$

The units matter. A probability density normalized to one would tell us where a molecule tends to sit while throwing away how many molecules are there. In the toy pore, doubling every local count would leave that normalized picture unchanged.

Subtracting the two integrals gives a useful way to see where the working capacity comes from,

$$
\Delta N=\int_{\mathcal V}
[\rho_{65}(\mathbf r)-\rho_{5.8}(\mathbf r)]\,d\mathbf r.
$$

A region that stays full at both pressures contributes little, even if it is the brightest spot in both density plots. To compare cells of different sizes, we divide the delivered count by the cell volume and convert the count to gas volume at the benchmark reference conditions.

We tested whether the extra supervision helped by keeping the network backbone and replacing its density output with a direct prediction of uptake. In this comparison the scalar model had **7.2 times the mean absolute uptake error** of the density model.

A good integral can still hide a poor spatial prediction. An overestimate near one wall can cancel an underestimate near the opposite wall. The next figure compares the fields before integration.

{% include figure.liquid loading="eager" path="assets/img/blog/madfield_density.png" alt="Reference densities and spatial prediction errors for a MOF and an amorphous carbon across three models." class="img-fluid rounded z-depth-1" zoomable=true caption="<strong>Predicted CH₄ density fields and their error.</strong> Columns: the framework, the cDFT reference density (gray), and the per-voxel error of MADField, DeepAPD, and SorbIIT (red marks larger error); rows are an in-distribution QMOF and an out-of-distribution amorphous carbon. MADField stays near-white in both — Tanimoto similarity T near 1 — while the baselines accumulate visible error, especially on the unseen material. Adapted from our paper." %}

## Learning from two simulation methods

We could generate many more training examples with cDFT than with GCMC. We first trained on 280,000 cDFT calculations covering 4,000 MOFs and nine adsorbates. We then fine-tuned that model on a GCMC dataset 14.7 times smaller. We call the two models MADField-cDFT and MADField-GCMC.

{% include figure.liquid loading="eager" path="assets/img/blog/madfield_multifidelity.png" alt="A model is pretrained on cDFT density fields and fine-tuned on a smaller GCMC dataset." class="img-fluid rounded z-depth-1" zoomable=true caption="<strong>Multi-fidelity training.</strong> MADField is pre-trained on a large, low-fidelity cDFT dataset, then fine-tuned on a small, high-fidelity GCMC dataset — combining cDFT's broad coverage with GCMC's accuracy. Adapted from our paper." %}

The distinction is easiest to see by asking two different questions. First, how close are the predicted working capacities to the GCMC values across the database? In the plots below, each point represents one framework. A point above the diagonal means we predicted too much deliverable methane.

{% include figure.liquid loading="eager" path="assets/img/blog/madfield_parity.png" alt="Three parity plots compare predicted and GCMC-reference methane working capacities." class="img-fluid rounded z-depth-1" zoomable=true caption="<strong>Working capacity accuracy across models.</strong> Predicted versus GCMC-reference working capacity over all 270,583 frameworks; the dashed line is \(y=x\) and each panel's MAE is in cm³/cm³. MADField-GCMC tracks the reference most tightly (MAE 4.1), but MADField-cDFT — trained on the approximate cDFT data alone — is already second (6.2), ahead of the strongest learned baseline, Uni-MOF (13.0). Adapted from our paper." %}

Second, which materials would we send for further simulation? This is where the small region near the top of the ranking matters far more than the crowded center of the plot.

## Finding 167 materials among 270,583

Only 167 frameworks meet the benchmark threshold of 200 cm³ of deliverable methane per cm³ of material. Suppose we can afford to check 4,716 candidates. A uniformly random selection would contain about $$4716\times167/270583\approx2.9$$ targets on average. Starting at the top of the MADField-GCMC ranking recovers **95% of the 167 targets** within the same budget.

{% include figure.liquid loading="eager" path="assets/img/blog/madfield_screening.png" alt="Recall versus frameworks screened and average precision versus inference time for methane working-capacity ranking." class="img-fluid rounded z-depth-1" zoomable=true caption="Read the left panel at a fixed number of frameworks checked to compare recall. The right panel compares average precision with inference time. The timings exclude training and label generation. Adapted from our MADField paper." %}

The last few targets are expensive. In [Figure 5 of the paper](https://arxiv.org/html/2606.21284v1#S4.F6), reaching all 167 takes 16,759 checks. That is more than three times the budget for 95% recall.

Average precision summarizes how early the targets appear by averaging the precision at each target's rank. Fine-tuning raised it from 0.068 to 0.557. That improvement is easy to miss if we look only at the change in mean absolute working-capacity error, from 6.2 to 4.1 cm³/cm³.

## What carries over to another material?

A new MOF can still resemble the structures used for training. An amorphous carbon lacks their repeating crystal order. To see how the models handle that change, we can repeat the prediction at many pressures and plot the resulting uptake curve, or *isotherm*.

{% include figure.liquid loading="eager" path="assets/img/blog/madfield_isotherms.png" alt="Methane isotherms compare model predictions with reference values for a MOF and an amorphous carbon." class="img-fluid rounded z-depth-1" zoomable=true caption="<strong>Representative CH₄ isotherms (uptake vs. pressure).</strong> For both an in-distribution QMOF and an out-of-distribution amorphous carbon, MADField (red) tracks the cDFT reference (circles) across the full pressure range, while the uptake baselines drift off. Adapted from our paper." %}

These curves compare predictions with a simulation reference. The screening results likewise concern single-component adsorption under the assumptions of the benchmark. A mixture introduces competition for the same pore space, and agreement with a force field leaves experimental accuracy open.

For a storage application, the two points on the curve still have a simple interpretation. An error that shifts the whole curve up by the same amount cancels in the difference. An error at just the lower pressure can reverse the ranking even when the high-pressure prediction is exact.

## References

- <span id="ref-burner2023"></span>Burner, J., et al. (2023). ARC-MOF: A Diverse Database of Metal-Organic Frameworks with DFT-Derived Partial Charges and Descriptors for Enhanced Machine Learning Predictions. *Chemistry of Materials*. <a href="#cite-burner2023" class="reversefootnote" role="doc-backlink">↩</a>
- <span id="ref-evans1979"></span>Evans, R. (1979). The nature of the liquid-vapour interface and other topics in the statistical mechanics of non-uniform, classical fluids. *Advances in Physics*, 28(2):143–200. <a href="#cite-evans1979" class="reversefootnote" role="doc-backlink">↩</a>
- <span id="ref-adams1975"></span>Adams, D. J. (1975). Grand canonical ensemble Monte Carlo for a Lennard-Jones fluid. *Molecular Physics*, 29. <a href="#cite-adams1975" class="reversefootnote" role="doc-backlink">↩</a>
- <span id="ref-dubbeldam2016"></span>Dubbeldam, D., Calero, S., Ellis, D. E. & Snurr, R. Q. (2016). RASPA: molecular simulation software for adsorption and diffusion in flexible nanoporous materials. *Molecular Simulation*, 42. <a href="#cite-dubbeldam2016" class="reversefootnote" role="doc-backlink">↩</a>
