---
layout: post
title: "MADField: Multi-fidelity Amortized Density Field for Adsorption in Nanoporous Materials"
date: 2026-06-22
last_updated: 2026-12-31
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

## Gas adsorption and methane storage

Gas adsorption refers to the accumulation of gas molecules on the surface of a material, e.g., inside the pores of a porous solid. We call the material the **adsorbent** and the adsorbed gas the **adsorbate**. The amount of gas adsorbed at a given temperature and pressure is called the **uptake**.

One application of gas adsorption is methane storage. Suppose that we would like to maximize the amount of methane we can deliver from a tank filled with a porous material. Would it suffice to find a material that adsorbs the largest amount of methane at high pressure? An issue is that some of the methane remains adsorbed even after we decrease the pressure.

{% include figure.liquid loading="eager" path="assets/img/blog/madfield_delivery.svg" alt="The same pore holds twelve green molecules at high pressure and four at low pressure." class="img-fluid mx-auto d-block" zoomable=true caption="An illustrative pore at two pressures. Twelve molecules enter an initially empty pore and four remain after discharge, so eight are delivered. The counts are invented for the example." %}

Hence, the quantity we would like to maximize is the difference between the uptake at the two pressures, which is called the **working capacity**. In our [MADField paper](https://arxiv.org/abs/2606.21284), we compared the methane uptake at 65 bar and 5.8 bar at a temperature of 298 K. The materials are metal–organic frameworks (MOFs), porous crystals in which metal centers are connected by organic linkers.

The material with the largest uptake at high pressure does not necessarily have the largest working capacity. For example, consider another pore of the same volume that adsorbs 15 molecules at high pressure and 9 molecules at low pressure. Although it adsorbs 3 more molecules at high pressure than the pore in the figure, we can only recover 6 molecules, i.e., 2 fewer than in the previous example.

To find the best material, we therefore need the uptake of every candidate at both pressures. In this work, we developed **MADField**, a neural network that predicts the spatial density of gas molecules given the material, gas species, temperature, and pressure. We obtain the uptake by integrating the predicted density. Using MADField, we could identify 95% of the high-capacity materials by examining only the top 1.7% of the candidates in our methane storage benchmark.

We would like to explain two design choices behind this result. First, why would we predict an entire density field when we are only interested in a scalar quantity? Second, how can we utilize simulation data with different levels of accuracy and computational cost?

## Screening porous materials

We compared two pores in the above example. How many materials would we have to compare in practice? A wide variety of porous materials have been studied for gas storage and separation, including zeolites, MOFs, covalent organic frameworks (COFs), and amorphous carbons. The 2025 Nobel Prize in Chemistry, awarded to Robson, Kitagawa, and Yaghi for the design and synthesis of MOFs (<span id="cite-nobel2025"></span>[Nobel Prize in Chemistry, 2025](#ref-nobel2025)), reflects how central this class of materials has become.

Hundreds of thousands of such materials have been synthesized, and millions more have been proposed computationally (<span id="cite-wilmer2012"></span>[Wilmer et al., 2012](#ref-wilmer2012)). Given a limited computational budget, how can we identify the materials that satisfy the requirements of a particular application?

{% include figure.liquid loading="eager" path="assets/img/blog/madfield_csd_mofs.svg" alt="Annual additions and cumulative MOF entries in the Cambridge Structural Database through 2025." class="img-fluid rounded z-depth-1" zoomable=true caption="<strong>MOFs deposited in the Cambridge Structural Database.</strong> The number of MOF crystal structures in the CSD has grown from a few hundred in the 1980s to about 137,000 by 2025. And that is only the synthesized space — before the millions more proposed computationally — which is what makes finding the best adsorbent a needle-in-a-haystack search. Data: the CSD MOF subset, counted by deposition year (CSD 2026.1)." %}

## Computing the uptake

The most direct approach is to compute the working capacity of every candidate. In our methane storage example, the ARC-MOF database (<span id="cite-burner2023"></span>[Burner et al., 2023](#ref-burner2023)) contains 270,583 MOFs. For each of them, we have to evaluate the uptake at two pressures, which results in 541,166 adsorption calculations. Let us first consider how we can perform a single calculation.

The adsorbed molecules keep moving, so the uptake is an average number of molecules. We obtain it from a density, which also tells us where the molecules are. Write $$\rho_P(\mathbf r)$$ for the average number of molecules per cubic ångström at position $$\mathbf r$$ and pressure $$P$$, keeping the temperature fixed. Integrating over the unit cell gives the mean count,

$$
\note{gray}{N(P)}{mean count} = \int_{\mathcal V}\note{teal}{\rho_P(\mathbf r)}{density}\,d\mathbf r.
$$

There are two main ways to compute this density by simulation. They differ in accuracy and cost, which will matter when we choose the training data.

Grand canonical Monte Carlo (GCMC) samples arrangements of molecules at equilibrium under a chosen force field (<span id="cite-adams1975"></span>[Adams, 1975](#ref-adams1975), <span id="cite-dubbeldam2016"></span>[Dubbeldam et al., 2016](#ref-dubbeldam2016)). To estimate the density, we divide the pore into small boxes, average the count in each box and divide by the box volume. This is the more accurate of the two, but it takes several hours per material and condition.

Classical density functional theory (cDFT) skips the molecules and solves for the density directly. It varies a trial density to minimize a thermodynamic functional (<span id="cite-evans1979"></span>[Evans, 1979](#ref-evans1979)). This is faster, but the approximation in that functional can introduce systematic errors even after the iterations converge.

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

Is the faster method fast enough to screen the entire database? Our own cDFT dataset of 280,000 calculations took 3,600 GPU hours, i.e., about 46 seconds per calculation. At the same rate, the 541,166 calculations would take about 290 GPU-days. We would have to pay this cost again for another gas or temperature.

A common limitation of the two approaches is that we need to solve a separate problem for each combination of material, gas species, temperature, and pressure. Can we utilize the results of previous simulations to predict the solution for a new combination? This motivates us to learn a mapping from these inputs to the equilibrium density field. The cost of generating the training data and training the model is then *amortized* over subsequent predictions.

{% include figure.liquid loading="eager" path="assets/img/blog/illustrations/madfield_density_map.svg" alt="A pore, methane and conditions enter a network that predicts a spatial density grid." class="img-fluid rounded mx-auto d-block" width="100%" zoomable=true caption="MADField estimates the equilibrium methane density in a single inference call. In our benchmark script, this takes about 0.1 seconds per calculation, including the time to load the data. Darker cells indicate higher number density. The field is schematic and illustrates the output units. Our simulation references come from iterative calculations. <a href='/assets/img/blog/madfield_rho.png'>Original prediction example</a>." %}

## Why predict the density field?

Given that our goal is to predict the uptake $$N$$, the most straightforward approach would be to train a regression model with a scalar output. Why introduce the additional complexity of predicting $$\rho_P(\mathbf r)$$ at every point in the unit cell?

Let us first ask how much information we lose by using only the uptake as supervision. Consider the simplest pore we can think of, a narrow tube in which the gas molecules line up in a single row. We treat the molecules as beads that cannot overlap, for which we can compute both the density and the uptake exactly (see the <a href="/blog/2026/adsorption-gcmc-classical-dft/">adsorption tutorial</a>). The following figure compares two such tubes. On the right, we plot the uptake against the pressure at a fixed temperature, a curve called an **isotherm**.

{% include figure.liquid loading="lazy" path="assets/img/blog/ads_twins.svg" class="img-fluid" zoomable=true alt="Two tubes at the same pressure hold 2.1 beads each. In the first the beads gather at the walls, in the second they gather in the middle. Their isotherms lie almost on top of each other." caption="Two tubes with different walls. Left: the density at the pressure marked by the black dot. In tube 1 the beads gather at the ends, and in tube 2 they gather in the middle. Right: their isotherms are almost the same at every pressure." %}

In the first tube, the beads are attracted to the two ends, whereas in the second tube, they are attracted to the center. At the pressure marked by the black dot, both hold 2.1 beads on average. Over the whole range of pressures, their uptakes never differ by more than 0.09 beads. Hence, two materials with almost identical uptake can have very different adsorption sites, and a model trained on the uptake alone would never see the difference.

The density keeps this information. The regions where it concentrates are the binding sites of the gas, so we can inspect which part of the pore holds the molecules. It also shows where the working capacity comes from. Subtracting the integrals at the two pressures gives

$$
\Delta N=\int_{\mathcal V}
\bigl[\note{teal}{\rho_{65}(\mathbf r)}{at 65 bar} - \note{teal}{\rho_{5.8}(\mathbf r)}{at 5.8 bar}\bigr]\,d\mathbf r.
$$

A region that stays full at both pressures contributes little, even if it is the brightest spot in both density plots. To compare cells of different sizes, we divide the delivered count by the cell volume. It is common to express the count as the volume the gas would fill outside the material at standard temperature and pressure (STP), i.e., 0 °C and about 1 bar. The unit is then cm³ of gas per cm³ of material. This number can be much larger than one because the gas is far denser inside the pores.

Does predicting the density field also improve the accuracy of the uptake prediction? To verify this, we trained a model with the same backbone to directly predict the uptake. On held-out MOFs and averaged over nine gases, its mean absolute error was 5.91 cm³(STP) of gas per gram of material, compared to 0.82 for the model trained to predict the density field. In other words, the error was **7.2 times** larger. Note that this compares the uptake at a single condition. We will come back to the working capacity later.

Why would it be easier to learn an entire field than a single number? We have not isolated the cause, but there are two plausible reasons. First, each simulation provides a target at every point of the cell, whereas the scalar model learns from a single number. Second, the density at a point mainly depends on the nearby atoms, and similar local environments appear in many different materials. The scalar model has to learn both how each environment attracts the gas and how to add up their contributions. When we predict the density, the second part is simply an integral, which we compute without learning.

For this last step, the predicted density has to integrate to the uptake. Which density should the model then predict? Density prediction is not new (<span id="cite-sun2024"></span>[Sun & Siepmann, 2024](#ref-sun2024), [Burner et al., 2026](#ref-burner2026)), but the units matter. A density normalized to one tells us where a molecule tends to sit, while throwing away how many molecules are there. In the pore of the first figure, doubling every local count would leave the normalized picture unchanged. A predictor of a normalized field therefore needs a separate estimate of the uptake, and a model that takes the uptake as an input already assumes we have solved that part of the problem. MADField predicts molecules per cubic ångström, so its integral is the count.

Conversely, a small error in the uptake does not necessarily imply that the predicted density is accurate. For example, overestimating the density near one adsorption site and underestimating it near another site can result in the correct integral. We therefore also evaluated the predicted density fields directly.

To measure how well two density fields agree, we use the *Tanimoto similarity*. For two fields with values $$a_i$$ and $$b_i$$ on a grid, it is defined as

$$T = \frac{\noteup{teal}{\sum_i a_i b_i}{overlap}}{\sum_i a_i^2 + \sum_i b_i^2 - \sum_i a_i b_i},$$

which is one if the two fields are identical and zero if they do not overlap. Some of the baselines only predict a normalized density, so we normalize every field to integrate to one before computing the similarity. The score therefore tells us whether the gas is in the right places, and it does not notice if we double the number of molecules. This complements the uptake error, which only measures the number.

{% include figure.liquid loading="eager" path="assets/img/blog/madfield_density.png" alt="Reference densities and spatial prediction errors for a MOF and an amorphous carbon across three models." class="img-fluid rounded z-depth-1" zoomable=true caption="<strong>Predicted CH₄ density fields and their error.</strong> Columns: the framework, the cDFT reference density, and the results of MADField, DeepAPD, and SorbIIT. Gray shows the density, and red marks where the error is large after normalizing the fields. T is the Tanimoto similarity. Top: a MOF from the QMOF database, similar to the training data (ID). Bottom: an amorphous carbon, a class of materials absent from training (OOD). MADField shows almost no red for the MOF and some for the carbon, while the baselines show much more. Adapted from our paper." %}

The figure only shows one MOF and one amorphous carbon. On average, MADField also predicts the density field accurately, not just its integral. Across held-out MOFs, the mean Tanimoto similarity is **0.996** for the cDFT densities and **0.965** for the GCMC densities. The strongest density baseline on MOFs, DeepAPD (<span id="cite-burner2026"></span>[Burner et al., 2026](#ref-burner2026)), achieves **0.943** and **0.891**. On amorphous carbons, the similarity decreases to **0.885** for MADField, compared to **0.492** for SorbIIT and **0.418** for DeepAPD.

### Using the prediction to initialize a solver

Some applications require a converged cDFT solution rather than a prediction. Can MADField still help? The cDFT solver starts from an initial density and improves it step by step. Since MADField predicts an unnormalized density in physical units, we can directly use its prediction as the initial density. This cuts the number of iterations by **2.0×** and recovers convergence in **42%** of the cases that fail from the standard initialization.

Note that the result does not depend on trusting the neural network. The solver still checks convergence against its original equations, and the prediction only determines where it starts.

## Learning from two simulation methods

The remaining question is how to obtain the density fields for training MADField. While we would like to use GCMC to generate the training data, performing a large number of GCMC simulations is computationally expensive. On the other hand, cDFT allows us to generate a much larger dataset at the cost of introducing errors due to the approximate functional. The two kinds of error also behave differently. We can reduce the sampling error of GCMC by running longer simulations, but more iterations do not remove the error of the functional in cDFT.

Are the cDFT densities still useful for training? In the <a href="/blog/2026/adsorption-gcmc-classical-dft/#comparison-of-gcmc-and-classical-dft">adsorption tutorial</a>, we computed the density of methane in the crystal MOF-5 at 65 bar with both methods. With a simple functional, cDFT finds 120 molecules in the unit cell, whereas GCMC finds 101. Nevertheless, the correlation between the two density fields is 0.995. In other words, cDFT overestimates how many molecules there are, but it still finds where they are. A model can therefore learn the adsorption sites from many cDFT calculations and then correct the amount using a smaller number of GCMC simulations. This motivates our second design choice of using both sources of supervision.

We first trained on 280,000 cDFT calculations covering 4,000 MOFs and nine adsorbates. We then fine-tuned that model on a GCMC dataset 14.7 times smaller. We call the two models MADField-cDFT and MADField-GCMC.

{% include figure.liquid loading="eager" path="assets/img/blog/illustrations/madfield_training.svg" alt="Weights learned from 280,000 cDFT calculations initialize fine-tuning with a smaller GCMC dataset." class="img-fluid rounded mx-auto d-block" width="100%" zoomable=true caption="We transfer model weights from the broad cDFT training set to a GCMC dataset 14.7 times smaller. Both stages predict the same physical quantity. The grids illustrate the type of supervision and do not show measured errors. Based on our MADField paper. <a href='/assets/img/blog/madfield_multifidelity.png'>Original training diagram</a>." %}

How much do we gain by fine-tuning on GCMC data? To answer this question, we need a database for which the GCMC results are already known. For ARC-MOF, they have been published, so we compared the predicted working capacities with these reference values over the entire database. In the following figure, each MOF is counted at its reference value on the horizontal axis and its predicted value on the vertical axis. MOFs above the diagonal are overestimated.

{% include figure.liquid loading="eager" path="assets/img/blog/madfield_parity.png" alt="Three parity plots compare predicted and GCMC-reference methane working capacities." class="img-fluid rounded z-depth-1" zoomable=true caption="<strong>Working capacity accuracy across models.</strong> Predicted versus GCMC-reference working capacity over all 270,583 frameworks; WC stands for working capacity. Darker cells contain more frameworks, on a logarithmic scale. The red dashed line is \(y=x\), the green dashed lines mark 200 cm³/cm³, the threshold we use in the next section, and each panel's MAE is in cm³/cm³. MADField-GCMC tracks the reference most tightly (MAE 4.1), but MADField-cDFT — trained on the approximate cDFT data alone — is already second (6.2), ahead of the strongest learned baseline, Uni-MOF (13.0). Adapted from our paper." %}

Fine-tuning reduces the mean absolute error from 6.2 to 4.1 cm³/cm³. However, for the purpose of screening, we are mainly interested in the small fraction of materials with high working capacities. How many of these materials can we identify given a fixed budget for additional simulations?

## Finding 167 materials among 270,583

Only 167 frameworks meet the benchmark threshold of 200 cm³ of deliverable methane per cm³ of material. Suppose we can afford to check 4,716 candidates. A uniformly random selection would contain about $$4716\times167/270583\approx2.9$$ targets on average. Starting at the top of the MADField-GCMC ranking recovers **95% of the 167 targets** within the same budget.

Did the model simply remember these materials? The structures we used for GCMC fine-tuning also come from ARC-MOF, so the model has seen some of the frameworks in this ranking. However, none of the 167 targets were in the training set.

{% include figure.liquid loading="eager" path="assets/img/blog/madfield_screening.png" alt="Recall versus frameworks screened and average precision versus inference time for methane working-capacity ranking." class="img-fluid rounded z-depth-1" zoomable=true caption="Read the left panel at a fixed number of frameworks checked to compare recall. The right panel compares average precision, defined below, with inference time. The baselines are models that predict the uptake directly. The timings exclude training and label generation. Adapted from our MADField paper." %}

The last few targets are harder to find. To recover all 167 materials, we would need to evaluate 16,759 candidates ([Figure 5 of the paper](https://arxiv.org/html/2606.21284v1#S4.F6)), more than three times the number required to achieve 95% recall.

The recall depends on how many candidates we can afford to check. To compare entire rankings with a single number, we also reported the *average precision* in the right panel. It summarizes how early the targets appear by averaging the precision at each target's rank.[^ap] Fine-tuning raised it from 0.068 to 0.557, and the strongest learned baseline achieves 0.010.[^baselines] This improvement is easy to miss if we only look at the mean absolute error of the working capacity, which decreases from 6.2 to 4.1 cm³/cm³.

Why does a small change in the error make such a large difference? Consider the middle panel of the figure on working capacity accuracy, above the horizontal green line and to the left of the vertical one. MADField-cDFT predicts that these MOFs exceed the threshold, although they do not. They are a tiny fraction of the 270,583 MOFs, so they hardly affect the mean error. However, there are only 167 targets, so even a small fraction of the database is enough to push the targets down the ranking. For example, if there are ten false candidates for each target, the precision is below 0.1. After fine-tuning, this region is almost empty.

A good ranking only helps if it is cheaper than the simulations it replaces. How much time does it take? In our timing comparison, inference per material was about 250,000 times faster than the GCMC reference. That comparison excludes generating training labels and fitting the model.

## Generalization to other classes of materials

So far, most of our results concerned MOFs, which are also the materials used for training. We have already seen that the density remains fairly accurate for amorphous carbons. How well does the uptake generalize to a different class of materials, e.g., amorphous carbons without the periodic structure of MOFs? To investigate this, we varied the pressure at a fixed temperature and compared the resulting isotherms.

{% include figure.liquid loading="eager" path="assets/img/blog/madfield_isotherms.png" alt="Methane isotherms compare model predictions with reference values for a MOF and an amorphous carbon." class="img-fluid rounded z-depth-1" zoomable=true caption="<strong>Representative CH₄ isotherms (uptake vs. pressure).</strong> For both an in-distribution QMOF and an out-of-distribution amorphous carbon, MADField (red) tracks the cDFT reference (circles) across the full pressure range, while the uptake baselines drift off. The uptake is in cm³/g and the pressure in bar. Adapted from our paper." %}

For in-distribution MOFs, MADField most closely reproduces the reference isotherm, although strong baselines such as Uni-MOF (<span id="cite-wang2024"></span>[Wang et al., 2024](#ref-wang2024)) also perform reasonably well. The difference is more pronounced when we consider classes of materials absent from training. For amorphous carbons (<span id="cite-thyagarajan2020"></span>[Thyagarajan & Sholl, 2020](#ref-thyagarajan2020)), polymers of intrinsic microporosity (PIMs), hyper-cross-linked polymers, and kerogens[^kerogen], MADField still closely follows the reference isotherms, whereas the baselines we evaluated exhibit larger errors.

Does this generalization come from pretraining on cDFT, or would the GCMC data have been sufficient? To answer this question, we also trained the same model on GCMC data alone. On MOFs, the uptake error increased from 0.58 to 1.68 cm³(STP)/g. On the disordered materials absent from training, it increased from 0.62 to 13.60 cm³(STP)/g. Hence, the broad coverage of the cDFT data is particularly important for new classes of materials, while the GCMC data improves the fidelity.

How much do such errors in the uptake matter for methane storage? This depends on where they occur in the isotherm. Recall that the working capacity is the difference between two points on the curve. An error that shifts the whole curve up by the same amount cancels in the difference. An error at just the lower pressure can reverse the ranking even when the high-pressure prediction is exact.

## Conclusion

In this work, we studied how to predict gas adsorption by learning the equilibrium density field from cDFT and GCMC simulations. Predicting the density field improved the accuracy of the uptake prediction and also allowed us to initialize the cDFT solver. Pretraining on cDFT data was particularly helpful when generalizing to classes of materials absent from the GCMC fine-tuning dataset.

There are several limitations to our study. We only considered single-component adsorption, whereas in a gas mixture, different species compete for the same adsorption sites. Also, we evaluated our predictions against simulations performed with a given force field and a rigid, defect-free crystal. A model that reproduces the GCMC results perfectly would still inherit these assumptions. How well the resulting ranking agrees with experimental measurements is an important question that remains to be addressed.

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
