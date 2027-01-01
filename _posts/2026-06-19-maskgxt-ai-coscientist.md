---
layout: post
title: "Human–AI Co-Discovery of a State-of-the-Art Crystal Structure Prediction Algorithm"
date: 2026-06-19
last_updated: 2027-01-01
description: "How a search for crystal generators led to MaskGXT, and why repeatedly predicting one correct crystal can miss other structures."
post_type: research
selected: true
authors: ["Kiyoung Seong", "Sungsoo Ahn"]
categories: [automated-discovery]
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

To search for a model, we first need a score that tells us which of two models is better. Suppose that there are two known crystal structures for a given chemical composition, like the two toy patterns below. We generate ten structures conditioned on this composition, and all ten structures accurately reproduce the first reference structure. Would we consider this a successful prediction?

{% include figure.liquid loading="eager" path="assets/img/blog/maskgxt_patterns.svg" alt="Two arrays have equal numbers of purple and gold sites. One alternates in both directions and one forms rows." class="img-fluid mx-auto d-block" zoomable=true caption="Two toy periodic patterns with the same composition. Pick a purple site in the interior. In the left pattern all four neighbors along the grid are gold. In the right pattern two are purple. These are illustrations, not model samples." %}

If our goal is to recover at least one of the reference structures, we have already achieved it with a single sample. However, a chemical composition may admit multiple crystal structures, called *polymorphs*. If we are interested in recovering as many polymorphs as possible, generating nine additional samples did not improve the coverage at all.

How can we quantify this? Let us say that a generated structure *matches* a reference if their unit cells and atom positions agree within fixed tolerances. The metric commonly used for CSP is the **match rate** (MR), which pairs each reference with one generated structure of the same composition and computes the fraction of the references that are matched. In contrast, **match-everyone-to-reference** (METRe) considers all the structures generated for a composition together and computes the fraction of the references matched by at least one of them (<span id="cite-martirossyan2025"></span>[Martirossyan et al., 2025](#ref-martirossyan2025)). In both cases, we generate as many structures for each composition as it has references.

In the above example, there are two references, so we generate two structures. Repeating the first structure twice gives 1/2 under both metrics. Now suppose that we generate one structure of each kind, without knowing which one will be paired with which reference. The two pairs are either both correct or both incorrect, so the match rate is still 1/2 on average. METRe, on the other hand, increases to 1. Hence, METRe allows us to observe an improvement in the coverage that the match rate does not.

Of course, this requires compositions with more than one reference. The standard benchmark, MP-20, consists of crystals from the Materials Project with at most 20 atoms per unit cell, and its splits are random, so the polymorphs of a composition can end up in different subsets. We therefore also used the *MP-20 polymorph split*, where all the structures associated with the same composition are assigned to the same subset. This is where we observed the largest improvement. On this split, MaskGXT achieves a METRe of 79.06%, compared to 70.87% for the strongest baseline we evaluated.

## Generative models for crystal structure prediction

How have previous works approached CSP? Learned crystal
generation has moved from early diffusion-based models such as CDVAE
(<span id="cite-xie2022"></span>[Xie et al., 2022](#ref-xie2022)) and DiffCSP
(<span id="cite-jiao2023"></span>[Jiao et al., 2023](#ref-jiao2023)), to
flow-based and stochastic-interpolant approaches such as FlowMM
(<span id="cite-miller2024"></span>[Miller et al., 2024](#ref-miller2024)),
OMatG (<span id="cite-hoellmer2025"></span>[Hoellmer et al., 2025](#ref-hoellmer2025)),
<span id="cite-luo2025"></span>[CrystalFlow](#ref-luo2025),
and MCFlow (<span id="cite-seong2026"></span>[Seong et al., 2026](#ref-seong2026)).
Some models, such as <span id="cite-zeni2025"></span>[MatterGen](#ref-zeni2025), consider the broader problem of generating new materials, whereas here the composition is given.

These models treat the atom positions as arbitrary points. However, crystals are typically highly symmetric. The *space group* of a crystal is the set of rotations, reflections, and translations that leave it unchanged. These operations map each atom to other atoms of the same crystal, and a *Wyckoff position* describes such a family of related sites. In parallel to the above works, symmetry-aware methods have explicitly incorporated this information, as in DiffCSP++
(<span id="cite-jiao2024"></span>[Jiao et al., 2024](#ref-jiao2024)),
Wyckoff Transformer (<span id="cite-kazeev2025"></span>[Kazeev et al., 2025](#ref-kazeev2025)),
SymmCD (<span id="cite-levy2025"></span>[Levy et al., 2025](#ref-levy2025)),
<span id="cite-zhu2024"></span>[WyCryst](#ref-zhu2024), <span id="cite-kelvinius2025"></span>[WyckoffDiff](#ref-kelvinius2025),
and CrystalFormer (<span id="cite-cao2025"></span>[Cao et al., 2025](#ref-cao2025)).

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

{% include video.liquid path="assets/video/maskgxt_agent_anim.mp4" class="img-fluid rounded z-depth-1 mx-auto d-block" poster="/assets/img/blog/maskgxt_agent.png" autoplay=true loop=true muted=true controls=true caption="<strong>The HACO loop.</strong> A tree-structured search organizes candidate CSP methods; each node is a complete generative model, and the number in it is its validation METRe in percent. The numbers in this video only illustrate the search. The measured values are shown in the next figure. The tree grows as idea, draft, debug, and improve operators are applied, while human input enters only sparsely as high-level mechanisms or objectives." %}

We organized the candidate programs into a search tree, where each child modifies the program of its parent, e.g., by fixing an implementation error or changing the representation of a crystal. Within each stage of the search, we allocated a common training budget and evaluated each candidate using the validation METRe. Hence, the search also depended on how well each method performed under this limited budget.

The search explored fourteen families of methods, including autoregressive transformers from language modeling, masked generative transformers from vision, and state-space interpolants from sequence modeling. Autoregressive models were straightforward to implement but tended to miss polymorphs. Several continuous approaches were unstable or too expensive under the search budget. The masked generative branch, borrowed from image generation, was not an obvious choice at the start. It kept improving, and eventually became MaskGXT.

{% include figure.liquid loading="eager" path="assets/img/blog/maskgxt_trajectory.png" alt="Validation METRe rises along a roughly five-hundred-trial search, with agent changes and human interventions annotated." class="img-fluid rounded z-depth-1 mx-auto d-block" zoomable=true caption="<strong>The research trajectory toward MaskGXT.</strong> Validation METRe against the number of trials; the black step line is the running best. The three shaded bands are the search stages, with the per-candidate budget escalating from 2h to 12h training and then 30m of sampling tuning." %}

Each gray point is one candidate, and the black curve indicates the best validation score obtained up to each iteration. The blue and orange markers indicate the changes proposed by the agent and by us, respectively. The masked generative transformer appears within the first twenty or so trials with a score just below 0.6, and the subsequent changes bring it to 0.79. Note that part of the increase after the first stage may come from training each candidate for 12 hours instead of 2. Even when the black curve remains flat, the agent may be exploring several different approaches. You can inspect the corresponding programs in the search tree below.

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

Since a crystal repeats in space, it suffices to describe one unit cell. We describe the cell by its three edge lengths and the three angles between them, and specify the atom positions as fractions of the cell vectors. We can then divide each of these numbers into bins and use the index of the bin as a token. However, the bins of a coordinate are not unrelated categories. Along one axis, coordinates 0.99 and 0.01 are only 0.02 apart across the cell boundary. A model that treats the first and last coordinate bins as unrelated loses that information.

MaskGXT encodes the cell, its symmetry and its atomic sites as discrete tokens, where the symmetry is described by the space group and the Wyckoff positions introduced above. As in MaskGIT, we hide some tokens during training and predict them from the rest. The atom types are given by the composition, so they are visible throughout. Generation starts with only the atom types known and all the other tokens masked. The model then predicts many missing tokens in parallel, commits to confident predictions and uses them as context for the next round.

{% include figure.liquid loading="eager" path="assets/img/blog/illustrations/maskgxt_tokens.svg" alt="Top: a sequence of twelve tokens, the same sequence with four entries hidden, and the four entries predicted. Bottom: a sequence in which only the atom type is known, followed by two copies whose first token is set to two different space groups." class="img-fluid rounded mx-auto d-block" width="100%" zoomable=true caption="S denotes the space group and L marks six lattice parameters. Each site adds a Wyckoff position W, three fractional coordinates X, Y, Z and an atom type M. Only one site is drawn, and a site is one atom of the unit cell. Bright purple marks predicted tokens. Top: during training, we hide a random part of a known crystal. Bottom: during generation, only the atom types are known. Each sample starts from a different likely space group, as explained below, and the model fills in the rest. Based on our MaskGXT paper. <a href='/assets/img/blog/maskgxt_overview.png'>Original model diagram</a>." %}

Which parts of this model came from the agent? The main algorithmic move did: recast CSP as masked discrete
token generation. Once that branch survived validation, HACO refined it with
periodic ordinal smoothing (nearby coordinate bins get partial credit even across a cell boundary, such as those of 0.99 and 0.01 above), confidence-ranked greedy decoding, and the
Transformer scaling choices that made the branch competitive.

Human steering entered more sparsely. We pointed the search toward
crystallographic structure where the agent lacked domain priors. First, we
suggested the explicit space group and Wyckoff tokens. Second, the same crystal
can be written as many different sequences. For example, an *orbit* is a set of atoms
that the symmetry operations map to each other, and the order in which we list
the atoms within an orbit, or orbits of the same kind, is arbitrary. We suggested shuffling this order
during training so that the model does not depend on it. Third, replacing a coordinate by its bin
discards its position within the bin, so we asked the agent to recover this
precision, which led to predicting a small continuous offset for each coordinate.
The agent then implemented these ideas, tested them, and kept the versions that improved validation METRe.

Hence, the agent identified masked generation as a promising approach and implemented most of the variants, while we provided domain-specific suggestions and high-level objectives at several stages of the search.

The last of our suggestions needs a longer explanation. It was motivated by the polymorph coverage problem that we discussed at the beginning of this post. How can we encourage the model to generate different polymorphs? Consider the two patterns in the first figure. If we rotate the alternating pattern by 90 degrees around one of its sites, it remains unchanged, whereas the rows of the second pattern become columns. The two patterns have different symmetries, so choosing the space group already determines which of the two we generate.

Now suppose that the model assigns probabilities of 90% and 10% to the two space groups. If we draw two samples independently, we obtain both patterns only 18% of the time. We proposed instead to distribute the samples across several likely space groups, i.e., to fix the space group token to a different value for each sample.[^iid] We call this *space group stratified sampling*. Given the space group, we can then use greedy decoding, which always selects the most likely tokens. Greedy decoding alone would generate the same structure every time, but here the variety comes from the space groups.

Note that different polymorphs can have the same space group, so sampling distinct space groups alone does not guarantee that we recover all the polymorphs.

## Effect of space group stratified sampling

How much does this modification actually help? Let us first consider the standard MP-20 split. Removing space group stratified sampling decreases METRe from 74.78% to 73.84%, while the match rate changes from 73.76% to 73.79% ([Table 5 in the paper](https://arxiv.org/html/2606.22866v1#S5.T5)). Had we evaluated the method using only the match rate, we would have concluded that this modification has no effect.

The difference in METRe is still small on this split. Recall that a composition with a single reference receives a single sample, in which case there is nothing to distribute. On the MP-20 polymorph split, whose test set retains compositions with multiple references, removing the modification decreases METRe from **79.06% to 75.50%**. Hence, to observe the effect clearly, we needed both a metric that measures the coverage and a test set with multiple references per composition.

How does the full model compare to previous methods? The strongest baseline on the polymorph split, <span id="cite-veljkovic2026"></span>[Crystalite](#ref-veljkovic2026), reached 70.87% METRe. The panels below also include MPTS-52, a more difficult benchmark with up to 52 atoms per unit cell. For the match rate, they show the *filtered* values, which count a generated structure as unmatched if it fails basic chemical or structural validity checks. This is why the match rate of MaskGXT on MP-20 is 67.1% here and 73.79% above.

The match rate does not tell us how accurate the matched structures are, so the panels also report the geometric error. RMSE is averaged over the matched structures only, so a model that matches only the easy crystals can achieve a low value. For the coverage-adjusted error (cRMSE), an unmatched reference incurs the matching tolerance, so a model cannot improve its score simply by missing the harder cases.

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
  <figcaption class="caption"><strong>MaskGXT benchmark results.</strong> The first four panels show the match rate and RMSE with filtering, and the last four show METRe and cRMSE. Higher MR and METRe are better; lower RMSE and cRMSE are better. Purple marks MaskGXT. It leads the evaluated match-rate and METRe columns, but Crystalite has lower MPTS-52 RMSE. Values are rounded for display. <a href="/assets/img/blog/maskgxt_results_bars.svg">Combined chart.</a></figcaption>
</figure>

In these panels, MaskGXT has the highest match rate and METRe, whereas Crystalite has the lower RMSE on MPTS-52. These numbers summarize whole test sets. To show the coverage for a single composition, the interactive visualization below shows the generated structures for compositions in the held-out polymorph split. For a composition with multiple reference structures, you can check how many samples we need to generate before we recover a second polymorph.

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

Coming back to the search, the ablation of space group stratified sampling also illustrates why the choice of the evaluation metric matters for algorithm discovery. In HACO, the validation score determines which programs we further develop. An improvement that is difficult to observe with the chosen metric, such as stratified sampling under the match rate, is therefore unlikely to be explored in subsequent iterations.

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

[^iid]: I.i.d. means independent and identically distributed. Here, non-i.i.d.
    sampling means deliberately splitting generation across likely space groups
    rather than drawing every sample from the same unconstrained distribution.
