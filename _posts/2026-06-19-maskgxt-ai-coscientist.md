---
layout: post
title: "Human–AI Co-Discovery of a State-of-the-Art Crystal Structure Prediction Algorithm"
date: 2026-06-19
last_updated: 2026-12-30
description: "How a search for crystal generators led to MaskGXT, and why repeatedly predicting one correct crystal can miss other structures."
post_type: research
selected: true
authors: ["Kiyoung Seong", "Sungsoo Ahn"]
categories: [materials-science]
tags: [ai-scientist, generative-models, crystal-structure-prediction, materials, masked-generative-models]
toc:
  sidebar: left
related_posts: false
published: true
---

<p style="color: #666; font-size: 0.9em; margin-bottom: 1.5em;">
<em>Note: This post accompanies our <a href="https://arxiv.org/abs/2606.22866">paper</a>. We released the code for both the <a href="https://github.com/kiyoung98/HACO">HACO search</a> and the resulting <a href="https://github.com/kiyoung98/maskgxt">MaskGXT model</a>.</em>
</p>

In our recent work, we developed a Human–AI Co-discovery system (HACO) and used it to search for a generative model for inorganic crystal structure prediction (CSP). Given a chemical composition, the goal of CSP is to predict the three-dimensional arrangement of the atoms forming a crystal.[^csp]

One of the outcomes of this search was a masked generative model called **MaskGXT**. In this post, we would like to share how we arrived at this particular model and which parts of the algorithm were proposed by the AI agent and by us.

## How do we evaluate a crystal structure prediction model?

Suppose that there are two known crystal structures for a given chemical composition. We generate ten structures conditioned on this composition, and all ten structures accurately reproduce the first reference structure. Would we consider this a successful prediction?

{% include figure.liquid loading="eager" path="assets/img/blog/maskgxt_patterns.svg" alt="Two arrays have equal numbers of purple and gold sites. One alternates in both directions and one forms rows." class="img-fluid mx-auto d-block" zoomable=true caption="Two toy periodic patterns with the same composition. Pick a purple site in the interior. In the left pattern all four neighbors along the grid are gold. In the right pattern two are purple. These are illustrations, not model samples." %}

If our goal is to recover at least one of the reference structures, we have already achieved it with a single sample. However, a chemical composition may admit multiple crystal structures, called *polymorphs*. If we are interested in recovering as many polymorphs as possible, generating nine additional samples did not improve the coverage at all.

To quantify this, we used **match-everyone-to-reference** (METRe), which evaluates the coverage of the reference structures (<span id="cite-martirossyan2025"></span>[Martirossyan et al., 2025](#ref-martirossyan2025)). In the above example, we would have to generate a sample matching the second reference structure to improve the coverage.

We observed the largest improvement on the *MP-20 polymorph split*, where all the structures associated with the same composition are assigned to the same subset. Consequently, the test set includes compositions with multiple reference structures. On this split, MaskGXT achieves a METRe of 79.06%, compared to 70.87% for the strongest baseline we evaluated.

## Generative models for crystal structure prediction

Learned crystal
generation has moved from early diffusion-based models such as CDVAE
(<span id="cite-xie2022"></span>[Xie et al., 2022](#ref-xie2022)) and DiffCSP
(<span id="cite-jiao2023"></span>[Jiao et al., 2023](#ref-jiao2023)), to
flow-based and stochastic-interpolant approaches such as FlowMM
(<span id="cite-miller2024"></span>[Miller et al., 2024](#ref-miller2024)),
OMatG (<span id="cite-hoellmer2025"></span>[Hoellmer et al., 2025](#ref-hoellmer2025)),
and MCFlow (<span id="cite-seong2026"></span>[Seong et al., 2026](#ref-seong2026)).

In parallel, symmetry-aware methods have explicitly incorporated space groups,
Wyckoff positions, and crystallographic constraints, as in DiffCSP++
(<span id="cite-jiao2024"></span>[Jiao et al., 2024](#ref-jiao2024)),
Wyckoff Transformer (<span id="cite-kazeev2025"></span>[Kazeev et al., 2025](#ref-kazeev2025)),
SymmCD (<span id="cite-levy2025"></span>[Levy et al., 2025](#ref-levy2025)),
and CrystalFormer (<span id="cite-cao2025"></span>[Cao et al., 2025](#ref-cao2025)).

Related approaches include <span id="cite-luo2025"></span>[CrystalFlow](#ref-luo2025) for flow-based generation and <span id="cite-zhu2024"></span>[WyCryst](#ref-zhu2024) and <span id="cite-kelvinius2025"></span>[WyckoffDiff](#ref-kelvinius2025) for representations built around symmetry. In contrast to the broader materials generation problem studied in <span id="cite-zeni2025"></span>[MatterGen](#ref-zeni2025), here the composition is given.

Many of these approaches adapt a generative modeling technique originally developed for a different domain to account for the structure of crystals. Given the recent progress in generative modeling, we were curious whether there were other approaches that could be successfully applied to CSP.

## Searching for a generator

In practice, testing even a single idea requires deciding how to represent the crystal, implementing the model, training it, and evaluating the generated structures. It is difficult for us to go through this process for every potentially relevant paper in generative modeling. This motivated us to explore to what extent we could automate this process using an AI agent.

Recent AI-for-science systems already show that language-model agents can help
with scientific search. FunSearch
(<span id="cite-romeraparedes2024"></span>[Romera-Paredes et al., 2024](#ref-romeraparedes2024))
and AlphaEvolve (<span id="cite-novikov2025"></span>[Novikov et al., 2025](#ref-novikov2025))
demonstrated program search for mathematical and algorithmic discovery. The AI
Scientist (<span id="cite-lu2024"></span>[Lu et al., 2024](#ref-lu2024);
<span id="cite-yamada2025"></span>[Yamada et al., 2025](#ref-yamada2025)), AIDE
(<span id="cite-jiang2025"></span>[Jiang et al., 2025](#ref-jiang2025)), and
Google's AI co-scientist (<span id="cite-gottweis2025"></span>[Gottweis et al., 2025](#ref-gottweis2025))
pushed toward hypothesis generation, code-level experimentation, and automated
research workflows.

In HACO, we asked the agent to search over generative modeling approaches from different domains and adapt them to CSP. It is worth distinguishing the two search spaces here. Given a composition, a generative model samples crystal structures. Given the CSP task, the agent proposes programs that train and evaluate such generative models.

{% include video.liquid path="assets/video/maskgxt_agent_anim.mp4" class="img-fluid rounded z-depth-1 mx-auto d-block" poster="/assets/img/blog/maskgxt_agent.png" autoplay=true loop=true muted=true controls=true caption="<strong>The HACO loop.</strong> A tree-structured search organizes candidate CSP methods; each node is a complete generative model. The tree grows as idea, draft, debug, and improve operators are applied, while human input enters only sparsely as high-level mechanisms or objectives." %}

We organized the candidate programs into a search tree, where each child modifies the program of its parent, e.g., by fixing an implementation error or changing the representation of a crystal. Within each stage of the search, we allocated a common training budget and evaluated each candidate using the validation METRe. Hence, the search also depended on how well each method performed under this limited budget.

The search explored fourteen families of methods, including autoregressive transformers from language modeling, masked generative transformers from vision, and state-space interpolants from sequence modeling. Autoregressive models were straightforward to implement but tended to miss polymorphs. Several continuous approaches were unstable or too expensive under the search budget. The masked generative branch, borrowed from image generation, was not an obvious choice at the start. It kept improving, and eventually became MaskGXT.

{% include figure.liquid loading="eager" path="assets/img/blog/maskgxt_trajectory.png" alt="Validation METRe rises along a roughly five-hundred-trial search, with agent changes and human interventions annotated." class="img-fluid rounded z-depth-1 mx-auto d-block" zoomable=true caption="<strong>The research trajectory toward MaskGXT.</strong> Validation METRe against the number of trials; the black step line is the running best. The three shaded bands are the search stages, with the per-candidate budget escalating from 2h to 12h training and then 30m of sampling tuning." %}

The black curve indicates the best validation score obtained up to each iteration. Even when this value remains constant, the agent may be exploring several different approaches. You can inspect the corresponding programs in the search tree below.

<div class="row justify-content-center my-4">
  <div class="col-12">
    <div class="position-relative">
      <iframe
        src="https://kiyoung98.github.io/HACO/"
        title="HACO search tree"
        loading="lazy"
        class="img-fluid rounded z-depth-1 d-block w-100"
        style="height: 70vh; border: 0;"
        allowfullscreen></iframe>
      <a href="https://kiyoung98.github.io/HACO/" target="_blank" rel="noopener"
         class="btn btn-light position-absolute"
         style="top: 0.5rem; right: 0.5rem; padding: 0.15rem 0.5rem; font-size: 0.7rem; line-height: 1.4; opacity: 0.9;">Open ↗</a>
    </div>
  </div>
</div>

## What can we mask in a crystal?

How can we apply a masked generative model originally developed for images to crystals? In MaskGIT (<span id="cite-chang2022"></span>[Chang et al., 2022](#ref-chang2022)), the model predicts a subset of masked image tokens conditioned on the remaining tokens. To apply the same idea to CSP, we first need to decide how to tokenize a crystal.

A crystal repeats in space. We describe one unit cell by its lengths and angles and specify atom positions as fractions of the cell vectors. Along one axis, coordinates 0.99 and 0.01 are only 0.02 apart across the cell boundary. A model that treats the first and last coordinate bins as unrelated loses that information.

MaskGXT encodes the cell, its symmetry and its atomic sites as discrete tokens. During training we hide some tokens and predict them from the rest. During generation the model predicts many missing tokens in parallel, commits to confident predictions and uses them as context for the next round.

{% include figure.liquid loading="eager" path="assets/img/blog/illustrations/maskgxt_tokens.svg" alt="A token sequence has four entries masked and then predicted. Sampling is divided across two space groups." class="img-fluid rounded mx-auto d-block" width="100%" zoomable=true caption="S denotes the space group and L marks six lattice parameters. Each site adds a Wyckoff position W, three fractional coordinates X, Y, Z and an atom type M. The letters stand for token types. Purple highlights predictions at the hidden positions. During sampling we divide the budget across likely space groups. Based on our MaskGXT paper. <a href='/assets/img/blog/maskgxt_overview.png'>Original model diagram</a>." %}

The main algorithmic move came from the agent: recast CSP as masked discrete
token generation. Once that branch survived validation, HACO refined it with
periodic ordinal smoothing (nearby coordinate bins get partial credit even across a cell boundary), confidence-ranked greedy decoding, and the
Transformer scaling choices that made the branch competitive.

Human steering entered more sparsely. We pointed the search toward
crystallographic structure where the agent lacked domain priors: explicit
space-group and Wyckoff tokens,[^wyckoff] symmetry-preserving orbit permutation, polymorph
coverage through space-group-stratified sampling, and an objective to recover
sub-bin coordinate precision. The agent then implemented these ideas, tested
them, and kept the versions that improved validation METRe.

Hence, the agent identified masked generation as a promising approach and implemented most of the variants, while we provided domain-specific suggestions and high-level objectives at several stages of the search.

One of our suggestions was motivated by the polymorph coverage problem discussed in the introduction. When the predicted probability of a particular space group is high, independent sampling may allocate most of the samples to this space group. We proposed to distribute the samples across several likely space groups.[^iid] Note that different polymorphs can have the same space group, so sampling distinct space groups alone does not guarantee that we recover all the polymorphs.

## Effect of space group stratified sampling

How much does this modification actually help? Removing space group stratified sampling decreases METRe on the MP-20 polymorph split from **79.06% to 75.50%**. Interestingly, the unfiltered match rate on MP-20 changes from 73.76% to 73.79% ([Table 5 in the paper](https://arxiv.org/html/2606.22866v1#S5.T5)). Had we evaluated the method using only the standard match rate, we would have concluded that this modification has little effect.

In the full comparison, <span id="cite-veljkovic2026"></span>[Crystalite](#ref-veljkovic2026), the strongest evaluated baseline on that polymorph split, reached 70.87% METRe. The panels below also report geometric error. For coverage-adjusted error (cRMSE), an unmatched reference incurs the matching tolerance, so a model cannot improve its score simply by missing the harder cases.

<figure class="my-4">
  <div class="row">
    <div class="col-12 col-md-6">
      {% include figure.liquid loading="lazy" path="assets/img/blog/maskgxt_results_01.svg" alt="MP-20 crystal match rates across six models, with MaskGXT highest at 67.1 percent." class="img-fluid" zoomable=true %}
    </div>
    <div class="col-12 col-md-6">
      {% include figure.liquid loading="lazy" path="assets/img/blog/maskgxt_results_02.svg" alt="MP-20 geometric RMSE across six models, with MaskGXT at 0.0325." class="img-fluid" zoomable=true %}
    </div>
    <div class="col-12 col-md-6">
      {% include figure.liquid loading="lazy" path="assets/img/blog/maskgxt_results_03.svg" alt="MPTS-52 crystal match rates across six models, with MaskGXT highest at 33.3 percent." class="img-fluid" zoomable=true %}
    </div>
    <div class="col-12 col-md-6">
      {% include figure.liquid loading="lazy" path="assets/img/blog/maskgxt_results_04.svg" alt="MPTS-52 geometric RMSE, where Crystalite is lower than MaskGXT." class="img-fluid" zoomable=true %}
    </div>
    <div class="col-12 col-md-6">
      {% include figure.liquid loading="lazy" path="assets/img/blog/maskgxt_results_05.svg" alt="MP-20 METRe coverage, with MaskGXT highest at 74.8 percent." class="img-fluid" zoomable=true %}
    </div>
    <div class="col-12 col-md-6">
      {% include figure.liquid loading="lazy" path="assets/img/blog/maskgxt_results_06.svg" alt="MP-20 coverage-adjusted RMSE, with MaskGXT lowest at 0.152." class="img-fluid" zoomable=true %}
    </div>
    <div class="col-12 col-md-6">
      {% include figure.liquid loading="lazy" path="assets/img/blog/maskgxt_results_07.svg" alt="Polymorph-split METRe coverage, with MaskGXT at 79.1 percent versus 70.9 percent for Crystalite." class="img-fluid" zoomable=true %}
    </div>
    <div class="col-12 col-md-6">
      {% include figure.liquid loading="lazy" path="assets/img/blog/maskgxt_results_08.svg" alt="Polymorph-split coverage-adjusted RMSE, with MaskGXT lowest at 0.132." class="img-fluid" zoomable=true %}
    </div>
  </div>
  <figcaption class="caption"><strong>MaskGXT benchmark results.</strong> Panels reproduce the paper’s filtered standard-CSP and held-out METRe comparisons. Higher MR and METRe are better; lower RMSE and cRMSE are better. Purple marks MaskGXT. It leads the evaluated match-rate and METRe columns, but Crystalite has lower MPTS-52 RMSE. Values are rounded for display. <a href="/assets/img/blog/maskgxt_results_bars.svg">Combined chart.</a></figcaption>
</figure>

The interactive visualization below shows the generated structures for compositions in the held-out polymorph split. For a composition with multiple reference structures, you can check how many samples we need to generate before we recover a second polymorph.

<div class="row justify-content-center my-4">
  <div class="col-12">
    <div class="position-relative">
      <iframe
        src="https://kiyoung98.github.io/MaskGXT/"
        title="MaskGXT crystal structure explorer"
        loading="lazy"
        class="img-fluid rounded z-depth-1 d-block w-100"
        style="height: 75vh; border: 0;"
        allowfullscreen></iframe>
      <a href="https://kiyoung98.github.io/MaskGXT/" target="_blank" rel="noopener"
         class="btn btn-light position-absolute"
         style="top: 0.5rem; right: 0.5rem; padding: 0.15rem 0.5rem; font-size: 0.7rem; line-height: 1.4; opacity: 0.9;">Open ↗</a>
    </div>
  </div>
</div>

This example also illustrates why the choice of the evaluation metric matters for algorithm discovery. In HACO, the validation score determines which programs we further develop. An improvement that is difficult to observe with the chosen metric is therefore unlikely to be explored in subsequent iterations.

## Discussion

To what extent can we generalize our experience with HACO to other scientific problems? We think that one of the main reasons we could apply this approach to CSP was the availability of a relatively inexpensive and informative evaluation procedure.

Given a fixed dataset, we could train a candidate model in a few hours and evaluate it using the validation METRe. This was sufficient to identify the masked generative model as a promising direction and further improve it. For other scientific problems, designing such an evaluation procedure may itself be a challenging research problem. For example, we may need to develop a small-scale experiment, a proxy task, or a scaling law that is predictive of the final performance.

Another issue is the amount of information generated by the agent. Even for a single project, it is difficult to go through hundreds of hypotheses, implementations, training logs, and failed experiments. An interesting direction would be to develop a system that summarizes which ideas have been tested and why they failed, so that researchers can decide when to provide additional domain knowledge, revisit the evaluation metric, or modify the objective of the search.

## References

- <span id="ref-cao2025"></span>Cao, Z., Luo, X., Lv, J. & Wang, L. (2025). Space Group Informed Transformer for Crystalline Materials Generation. [Science Bulletin](https://doi.org/10.1016/j.scib.2025.09.035). <a href="#cite-cao2025" class="reversefootnote" role="doc-backlink">↩</a>
- <span id="ref-chang2022"></span>Chang, H., Zhang, H., Jiang, L., Liu, C. & Freeman, W. T. (2022). MaskGIT: Masked Generative Image Transformer. [CVPR 2022](https://openaccess.thecvf.com/content/CVPR2022/html/Chang_MaskGIT_Masked_Generative_Image_Transformer_CVPR_2022_paper.html). <a href="#cite-chang2022" class="reversefootnote" role="doc-backlink">↩</a>
- <span id="ref-gottweis2025"></span>Gottweis, J., et al. (2025). Towards an AI Co-Scientist. [arXiv:2502.18864](https://arxiv.org/abs/2502.18864). <a href="#cite-gottweis2025" class="reversefootnote" role="doc-backlink">↩</a>
- <span id="ref-hoellmer2025"></span>Hoellmer, P., et al. (2025). Open Materials Generation with Stochastic Interpolants. [ICML 2025](https://proceedings.mlr.press/v267/hollmer25a.html). <a href="#cite-hoellmer2025" class="reversefootnote" role="doc-backlink">↩</a>
- <span id="ref-jiang2025"></span>Jiang, Z., et al. (2025). AIDE: AI-Driven Exploration in the Space of Code. [arXiv:2502.13138](https://arxiv.org/abs/2502.13138). <a href="#cite-jiang2025" class="reversefootnote" role="doc-backlink">↩</a>
- <span id="ref-jiao2023"></span>Jiao, R., et al. (2023). Crystal Structure Prediction by Joint Equivariant Diffusion (DiffCSP). [NeurIPS 2023](https://proceedings.neurips.cc/paper_files/paper/2023/hash/38b787fc530d0b31825827e2cc306656-Abstract-Conference.html). <a href="#cite-jiao2023" class="reversefootnote" role="doc-backlink">↩</a>
- <span id="ref-jiao2024"></span>Jiao, R., Huang, W., Liu, Y., Zhao, D. & Liu, Y. (2024). Space Group Constrained Crystal Generation (DiffCSP++). [ICLR 2024](https://openreview.net/forum?id=jkvZ7v4OmP). <a href="#cite-jiao2024" class="reversefootnote" role="doc-backlink">↩</a>
- <span id="ref-kazeev2025"></span>Kazeev, N., et al. (2025). Wyckoff Transformer: Generation of Symmetric Crystals (WyFormer). [ICML 2025](https://proceedings.mlr.press/v267/kazeev25a.html). <a href="#cite-kazeev2025" class="reversefootnote" role="doc-backlink">↩</a>
- <span id="ref-kelvinius2025"></span>Kelvinius, F. E., et al. (2025). WyckoffDiff: A Generative Diffusion Model for Crystal Symmetry. [ICML 2025](https://proceedings.mlr.press/v267/ekstrom-kelvinius25a.html).
- <span id="ref-levy2025"></span>Levy, D., et al. (2025). SymmCD: Symmetry-Preserving Crystal Generation with Diffusion Models. [ICLR 2025](https://openreview.net/forum?id=xnssGv9rpW). <a href="#cite-levy2025" class="reversefootnote" role="doc-backlink">↩</a>
- <span id="ref-lu2024"></span>Lu, C., Lu, C., Lange, R. T., Foerster, J., Clune, J. & Ha, D. (2024). The AI Scientist: Towards Fully Automated Open-Ended Scientific Discovery. [arXiv:2408.06292](https://arxiv.org/abs/2408.06292). <a href="#cite-lu2024" class="reversefootnote" role="doc-backlink">↩</a>
- <span id="ref-luo2025"></span>Luo, X., Wang, Z., Lv, J., Wang, L., Wang, Y. & Ma, Y. (2025). CrystalFlow: A Flow-Based Generative Model for Crystalline Materials. [Nature Communications](https://doi.org/10.1038/s41467-025-64364-4).
- <span id="ref-martirossyan2025"></span>Martirossyan, M. M., et al. (2025). All That Structure Matches Does Not Glitter (METRe). [NeurIPS 2025](https://proceedings.neurips.cc/paper_files/paper/2025/hash/390a00871e5593fcf8717f83b2c1395f-Abstract-Datasets_and_Benchmarks_Track.html). <a href="#cite-martirossyan2025" class="reversefootnote" role="doc-backlink">↩</a>
- <span id="ref-miller2024"></span>Miller, B. K., Chen, R. T. Q., Sriram, A. & Wood, B. M. (2024). FlowMM: Generating Materials with Riemannian Flow Matching. [ICML 2024](https://proceedings.mlr.press/v235/miller24a.html). <a href="#cite-miller2024" class="reversefootnote" role="doc-backlink">↩</a>
- <span id="ref-novikov2025"></span>Novikov, A., et al. (2025). AlphaEvolve: A Coding Agent for Scientific and Algorithmic Discovery. [arXiv:2506.13131](https://arxiv.org/abs/2506.13131). <a href="#cite-novikov2025" class="reversefootnote" role="doc-backlink">↩</a>
- <span id="ref-romeraparedes2024"></span>Romera-Paredes, B., et al. (2024). Mathematical Discoveries from Program Search with Large Language Models. [Nature](https://doi.org/10.1038/s41586-023-06924-6). <a href="#cite-romeraparedes2024" class="reversefootnote" role="doc-backlink">↩</a>
- <span id="ref-seong2026"></span>Seong, K., Ahn, S., Han, S. & Park, C. (2026). Multimodal Crystal Flow: Any-to-Any Modality Generation for Unified Crystal Modeling (MCFlow). [arXiv:2602.20210](https://arxiv.org/abs/2602.20210). <a href="#cite-seong2026" class="reversefootnote" role="doc-backlink">↩</a>
- <span id="ref-veljkovic2026"></span>Veljković, T. H., Rosenthal, J., Lončarić, I. & van de Meent, J.-W. (2026). Crystalite: A Lightweight Transformer for Efficient Crystal Modeling. [arXiv:2604.02270](https://arxiv.org/abs/2604.02270).
- <span id="ref-xie2022"></span>Xie, T., Fu, X., Ganea, O.-E., Barzilay, R. & Jaakkola, T. (2022). Crystal Diffusion Variational Autoencoder for Periodic Material Generation (CDVAE). [ICLR 2022](https://openreview.net/forum?id=03RLpj-tc_). <a href="#cite-xie2022" class="reversefootnote" role="doc-backlink">↩</a>
- <span id="ref-yamada2025"></span>Yamada, Y., Lange, R. T., Lu, C., Hu, S., Lu, C., Foerster, J., Clune, J. & Ha, D. (2025). The AI Scientist-v2: Workshop-Level Automated Scientific Discovery via Agentic Tree Search. [arXiv:2504.08066](https://arxiv.org/abs/2504.08066). <a href="#cite-yamada2025" class="reversefootnote" role="doc-backlink">↩</a>
- <span id="ref-zeni2025"></span>Zeni, C., et al. (2025). MatterGen: A Generative Model for Inorganic Materials Design. [Nature](https://doi.org/10.1038/s41586-025-08628-5).
- <span id="ref-zhu2024"></span>Zhu, R., Nong, W., Yamazaki, S. & Hippalgaonkar, K. (2024). WyCryst: Wyckoff Inorganic Crystal Generator Framework. [Matter](https://doi.org/10.1016/j.matt.2024.05.042).

[^csp]: Here, CSP means generating plausible inorganic crystal structures from
    chemical compositions. It is narrower than exhaustive first-principles
    search over all possible structures.

[^wyckoff]: A space group describes the symmetry operations of a crystal. A Wyckoff position describes a family of sites related by those operations.

[^iid]: I.i.d. means independent and identically distributed. Here, non-i.i.d.
    sampling means deliberately splitting generation across likely space groups
    rather than drawing every sample from the same unconstrained distribution.
