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

## One formula, several crystals

Suppose a database contains two crystals with the same chemical formula. We give a generative model the formula and ask for ten samples. All ten match the first crystal beautifully. How well did the model do?

{% include figure.liquid loading="eager" path="assets/img/blog/maskgxt_patterns.svg" alt="Two arrays have equal numbers of purple and gold sites. One alternates in both directions and one forms rows." class="img-fluid mx-auto d-block" zoomable=true caption="Two toy periodic patterns with the same composition. Pick a purple site in the interior. In the left pattern all four neighbors along the grid are gold. In the right pattern two are purple. These are illustrations, not model samples." %}

If we wanted one plausible structure, we could have stopped at the first sample. If we wanted to recover both known structures, nine more samples bought us nothing. Different crystalline forms of the same substance are called *polymorphs*. The possibility of missing one shaped both the model we ended up with and the way we searched for it.

In our crystal structure prediction (CSP) experiments, we used **match-everyone-to-reference** (METRe) to measure coverage of the known structures (<span id="cite-martirossyan2025"></span>[Martirossyan et al., 2025](#ref-martirossyan2025)). Once the first reference has a match, a closer copy of it cannot cover the second. This gives us a way to compare two generators even when both routinely produce a good first answer.

## Searching for a generator

Our Human–AI Co-discovery system (HACO) searched over methods for generating crystals. There were two very different kinds of samples in this project. A crystal generator produced atomic arrangements. The search agent proposed programs, each of which trained and evaluated a crystal generator.

{% include video.liquid path="assets/video/maskgxt_agent_anim.mp4" class="img-fluid rounded z-depth-1 mx-auto d-block" poster="/assets/img/blog/maskgxt_agent.png" autoplay=true loop=true muted=true controls=true caption="<strong>The HACO loop.</strong> A tree-structured search organizes candidate CSP methods; each node is a complete generative model. The tree grows as idea, draft, debug, and improve operators are applied, while human input enters only sparsely as high-level mechanisms or objectives." %}

We organized the programs into a tree. A child might repair a failed run or change the way its parent represented a crystal. Within a search stage, we trained the candidates under a common budget and compared their validation METRe. A promising idea that failed to train within that budget gave us little to build on.

The search explored fourteen families of methods. Autoregressive models were straightforward to implement but tended to miss polymorphs. Several continuous approaches were unstable or too expensive under the search budget. A branch borrowed from image generation kept improving.

{% include figure.liquid loading="eager" path="assets/img/blog/maskgxt_trajectory.png" alt="Validation METRe rises along a roughly five-hundred-trial search, with agent changes and human interventions annotated." class="img-fluid rounded z-depth-1 mx-auto d-block" zoomable=true caption="<strong>The research trajectory toward MaskGXT.</strong> Validation METRe against the number of trials; the black step line is the running best. The three shaded bands are the search stages, with the per-candidate budget escalating from 2h to 12h training and then 30m of sampling tuning." %}

The black curve records the best validation score so far. A long flat stretch can hide many distinct failures. The tree below lets you inspect those branches alongside the one we kept.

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

MaskGIT (<span id="cite-chang2022"></span>[Chang et al., 2022](#ref-chang2022)) learns to reconstruct missing image tokens from the visible ones. The agent proposed using the same idea for crystals. The first difficulty is deciding what plays the role of an image token.

A crystal repeats in space. We describe one unit cell by its lengths and angles and specify atom positions as fractions of the cell vectors. Along one axis, coordinates 0.99 and 0.01 are only 0.02 apart across the cell boundary. A model that treats the first and last coordinate bins as unrelated loses that information.

MaskGXT encodes the cell, its symmetry and its atomic sites as discrete tokens. During training we hide some tokens and predict them from the rest. During generation the model predicts many missing tokens in parallel, commits to confident predictions and uses them as context for the next round.

{% include figure.liquid loading="eager" path="assets/img/blog/maskgxt_overview.png" alt="Crystal tokenization, masked-token training, and space-group-stratified decoding in MaskGXT." class="img-fluid rounded z-depth-1 mx-auto d-block" zoomable=true caption="<strong>How MaskGXT works.</strong> (a) Tokenizing a crystal: one space group token, six lattice tokens, and five tokens per atom site. (b) Training reconstructs randomly masked tokens. (c) Sampling branches over space groups to cover polymorphs, then greedily unmasks the rest." %}

The agent developed the masked generation branch, including smoothing the training targets across neighboring coordinate bins with wraparound at the boundary. We suggested making crystallographic symmetry explicit. A *space group* describes the operations that preserve the crystal. A *Wyckoff position* describes a family of symmetry-related sites. Encoding these lets the model represent a group of related atoms together. We also suggested ways to permute equivalent groups during training and recover precision within a coordinate bin.

One human suggestion addressed the opening problem directly. If one space group is much more probable than the others, repeated independent draws can spend most of the sampling budget on it. We spread samples across likely space groups instead. Two polymorphs can share a space group, so this alone cannot guarantee coverage.

## What did the extra samples buy?

On the MP-20 polymorph split, removing space-group stratification lowered METRe from **79.06% to 75.50%**. The unfiltered MP-20 match rate barely moved, from 73.76% to 73.79% in the same comparison ([Table 5 in the paper](https://arxiv.org/html/2606.22866v1#S5.T5)). Judging this change by standard match rate alone would have given us little reason to keep it.

In the full comparison, Crystalite, the strongest evaluated baseline on that polymorph split, reached 70.87% METRe. The panels below also report geometric error. For coverage-adjusted error (cRMSE), an unmatched reference incurs the matching tolerance, so a model cannot improve its score simply by missing the harder cases.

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

The explorer shows samples from the held-out polymorph split. For a composition with several references, look for the first sample that adds a new match. That is the sample our opening generator never produced.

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

The same distinction mattered one level up in HACO. The agent could implement hundreds of variants, but the validation score determined which variants became parents of the next round. Choosing what counted as progress was one of the most consequential decisions we made in the search.

## References

- <span id="ref-chang2022"></span>Chang, H., Zhang, H., Jiang, L., Liu, C. & Freeman, W. T. (2022). MaskGIT: Masked Generative Image Transformer. [CVPR 2022](https://openaccess.thecvf.com/content/CVPR2022/html/Chang_MaskGIT_Masked_Generative_Image_Transformer_CVPR_2022_paper.html). <a href="#cite-chang2022" class="reversefootnote" role="doc-backlink">↩</a>
- <span id="ref-martirossyan2025"></span>Martirossyan, M. M., et al. (2025). All That Structure Matches Does Not Glitter (METRe). [NeurIPS 2025](https://proceedings.neurips.cc/paper_files/paper/2025/hash/390a00871e5593fcf8717f83b2c1395f-Abstract-Datasets_and_Benchmarks_Track.html). <a href="#cite-martirossyan2025" class="reversefootnote" role="doc-backlink">↩</a>
