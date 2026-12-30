---
layout: page
title: "Research map: editing guide"
permalink: /research-map/editing/
nav: false
---

The **Research** section follows Members on the homepage. The map reads `_data/publications.yml` for bibliographic metadata, `_data/research_map.yml` for paper analyses and connections, and `_data/research_map_keywords.yml` for the overcomplete keyword pool. The [complete analysis](/research-map/analysis/) and [keyword index](/research-map/keywords/) retain the detail outside the homepage map.

## Edit labels and categories

A work's `map_label` is its short station nickname. Use the paper's stated method shorthand when one is available, such as GEGL, GEEL, or LAMP. Papers with two introduced methods can show both, such as G-MF / G-BP. Use a descriptive nickname for studies without a named method. Its `label`, summaries, and bibliographic title remain unchanged. Taxonomy `map_label` supplies a short domain or concept name. The homepage shows the nickname, first venue, domain names, and one-sentence `summary`, with the full title on hover. Abstract-source comments in `_data/publications.yml` record the arXiv or publisher/conference/university record used; TeX formatting is normalized to readable text. Evidence remains in the complete analysis.

Edit `memberships` to change a work's categories. Each membership names a theme, its role (`central`, `used`, `evaluation`, or `parallel`), a source index, and an evidence locator. Each work requires a non-parallel major domain and a non-parallel major methodology. The overview uses domains; methodology annotations remain in the analysis. **Graphical models** covers classical BP, elimination, and partition-function inference. **General ML** covers general learning, sampling, graph models, language reasoning, control, and robustness. General ML retains the stable `d_deep` identifier and its existing paper assignments. Graph and language methods remain in the methodology annotations; their application domains determine their other memberships.

The 412-keyword pool is intentionally larger than the plotted taxonomy. Edit keyword labels and aliases in `_data/research_map_keywords.yml`, and work assignments in `_data/research_map.yml`. Keywords are retained for analysis and future editing; they are not diagram filters and do not automatically create connections. The `sim2real` alias supports reviewing the simulation/proxy-to-reality gap; the draft does not claim verified real-robot transfer.

## Contribution annotations

The homepage map shows domains, not contribution families. The complete analysis retains the families: Generative modeling, Symmetry, Representations, Learning & inference, Search & optimization, Reasoning, Agents, and Benchmarks.

Edit `contribution_categories` for labels, `map_contribution` for a work’s main family, and `map_contribution_reason` for its short rationale. Shape values remain as inactive metadata. The generated analysis records the rationale. Classify the central novelty from the existing contribution analysis and reviewed arXiv source. Using a flow model, an LLM, or equivariance alone does not determine the contribution. QHFlow and QHFlow2 both use Symmetry by the author’s choice; Symmetric replay also uses Symmetry. CORE-PO and veracity inference use Reasoning; MT-Mol and INDIBATOR use Agents. VibeProteinBench and RL4CO use Benchmarks. GFN approaches use Search & optimization: LS-GFN, LED-GFN, PBP-GFN, RxnFlow, and Adaptive Teachers. Optional `map_secondary_contributions` lists additional contribution-category IDs for the analysis; keep them distinct from the main `map_contribution`. These annotations are curated from each paper’s contribution analysis, not inferred automatically from methods or keywords. MaskGXT / HACO retains Agents as its main contribution and also shows Generative modeling. Edit `summary` for the one-sentence description under each name on the homepage and in the analysis. Keep it under about 120 characters so that it fits two lines.

**Electronic structure** contains GPWNO, QHFlow, and QHFlow2, replacing their Materials/Molecules appearances. Materials now covers crystals, porous materials, and catalysts. Original experimental descriptions and sources remain intact. The former combined Materials & electronic structure keyword remains in the overcomplete pool without an active domain mapping.

## Emphasis and members

A bold name marks a paper with Sungsoo Ahn as first or last author, or with a group member as first or co-first author. `is_group_led` in `scripts/research_map.py` applies the rule. There is no separate highlight list; `selected` in the bibliography does not affect the map.

The group comes from `members` and `alumni` in `_pages/about.md`. Set `emphasize_papers: false` on a person to leave out papers that qualify only through them. Each member has a `name` and `url`, with an optional `role` and `photo`. Photos are 144-pixel squares in `assets/img/members/`; a member without one gets a tile with initials.

## Layout

The generator writes a linked list of papers, newest first, to `_includes/research_map_overview.liquid`, and the domain keys to `_includes/research_map_legend.liquid`. The list is readable without JavaScript. `assets/js/research-map.js` then positions the entries and draws the tracks.

- Each domain has one straight track. `LANES` in the generator sets their order and the short key names for narrow screens. Every major domain needs an entry.
- Only papers are stations. A track connects adjacent papers in its domain, and thins where the domain has no paper for more than two years.
- A paper sits on the tracks of its `central` domains. With several, a white bar joins them. Every entry names its domains. Evaluation memberships stay in the analysis.
- From 860 pixels of map width, papers alternate sides at least 38 pixels apart. The script measures each entry, so a longer summary pushes the next one down. Below that width, the map is one column. Phones leave out the summaries.
- The domain keys stay at the top of the window while the map scrolls. Selecting one dims the other domains.

Order is chronological, but spacing is not a proportional calendar scale. Works before 2022 share one heading. Taxonomy `display_color` sets the track color, which must keep 3:1 contrast on white.

The earlier routed map is no longer on the homepage. Its layout model (`assets/js/research-map-model.js`, `scripts/research_map_layout.mjs`), data file (`assets/json/research-map.json`), and tests remain in the repository. The work-level `map_layout` hints and the legacy `x`, `y`, and `overview` fields affect only that model.

## Application-domain review

Domain assignments follow each paper's actual tasks, with source locators retained in `memberships`. Molecular graph generation and molecular language-model work stay under Molecules. Protein-interface language models stay under Proteins, perturbation reasoning under Cells, and crystal co-scientist work under Materials. Generic routing and independent-set optimization, generic graph architectures, and general language reasoning belong to General ML.

The review added missing evaluation memberships:

- [EPIC, Section 4.1](https://arxiv.org/html/2306.01310v3): molecular classification on NCI1, BZR, COX2, Mutagenicity, BBBP, BACE, and HIV; biological graph classification on PROTEINS and ENZYMES.
- [Wavelet diffusion, Sections 4.1 and 4.4](https://proceedings.neurips.cc/paper_files/paper/2023/file/427f20d90386fd27804f1831d6a3d48f-Paper-Conference.pdf): QM9 molecular generation alongside generic graph generation.
- [Non-backtracking GNN, Section 5.1](https://arxiv.org/html/2310.07430v2): Peptides-func and Peptides-struct alongside vision and generic node-classification tasks.
- [Node diffusion, Section 6.2](https://arxiv.org/html/2302.10506v5): protein–protein interaction (PPI) classification alongside citation networks and graph algorithmic reasoning.

These generic architecture papers retain a General ML membership; application evaluation memberships are recorded only where supported by experiments, and appear in the analysis rather than on the homepage. Classical BP and factor-transformation work is assigned to Graphical models.

## Conceptual connections

Curated `relationships` have a name, explanation, and evidence from both endpoints. `documented` means the shared mechanism is supported by those sources. `interpretive` means a conceptual parallel; its explanation should retain the material differences. Neither status asserts citation or historical influence.

A relationship’s optional `map_idea` names a specific shared mechanism. The homepage does not draw these connections; the earlier routed map did. The initial 14 pairs include **Local search improvement operators** between GEGL and LS-GFN: molecular mutation/crossover and trajectory backtracking/reconstruction refine generated candidates before reuse in training. Broad domain, methodology, and keyword overlap does not create an idea link.

`idea_window_years: 5` limits endpoint publication dates to five calendar years, inclusive, using the same earliest eligible arXiv/acceptance chronology as the main map. The explanations distinguish the two implementations without claiming citation or influence.

The canonical relationships, concept groups, keyword pool, and full analysis stay editable. Short explanations retain ASD-STE100-style descriptive writing: active voice, one point per sentence, and consistent technical names.

## Paper links and section copy

Each paper name is a native link. `paper_url` in the generator prefers the bibliography’s arXiv ID, then a reviewed arXiv source normalized to an abstract-page link. When neither exists, it uses a non-OpenReview publisher page or reviewed source, and finally the entry on the publications page.

The Research introduction and small attribution live in `_includes/research_map.liquid`. The exact two-sentence introduction precedes the figure; the muted credit below the figure links to [Kirill Neklyudov’s homepage](https://necludov.github.io/).

## Chronology and sources

Each work records candidate dates and selects the earliest eligible one:

```yaml
chronology:
  date: "2024-02-05"
  venue: arXiv
  basis: arxiv_version
  source: https://arxiv.org/abs/2402.05965v1
  version: 2402.05965v1
  author: Sungsoo Ahn
  events:
    - date: "2024-02-05"
      venue: arXiv
      basis: arxiv_version
      source: https://arxiv.org/abs/2402.05965v1
      version: 2402.05965v1
      author: Sungsoo Ahn
    - date: "2024-05-01"
      venue: ICML
      basis: conference_notification
      source: https://icml.cc/Conferences/2024/Dates
```

Conference papers and preprints follow the same rule: the earlier of **the first arXiv version listing Sungsoo Ahn as an author** and **the conference's acceptance notification**. Version dates come from arXiv's version-specific `updated` timestamp, not the base record's original `published` timestamp when authorship changed. Conference dates come from official calendars or calls for papers. They retain the calendar's displayed date, without converting an AoE deadline into a Korean date. Conference and year labels still follow the bibliography, independent of the ordering date. Titles and identifiers break ties at the same date. A theme still connects only adjacent papers after sorting.

The first-version author lists were checked for all 72 arXiv-backed works. Three papers require later versions: [Odd-cycle BP v2](https://arxiv.org/abs/1306.1167v2), January 1, 2018; [RL4CO v4](https://arxiv.org/abs/2306.17100v4), June 21, 2024; and [Antibody decoupling v2](https://arxiv.org/abs/2402.05982v2), May 27, 2024. Earlier versions are recorded in `excluded_arxiv_versions` with source links and the authorship reason.

For journals, a verified publication month (`basis: journal_month`) remains a fallback when neither an eligible arXiv version nor an independently verified acceptance date is available. HoliMol uses this fallback. The archived NIPS 2015 calendar omits the notification date, so Blossom BP currently uses its verified arXiv posting; the CFP's review-end date is not silently treated as an acceptance announcement. The NIPS 2016 notification window and both KDD 2025 notification rounds fall after the eligible arXiv versions, so their missing exact paper-specific dates do not affect the earliest event. These evidence boundaries are retained in each chronology's `note`.

ASSD retains its bibliographic discrepancy: the [official TMLR archive](https://jmlr.org/tmlr/papers/) gives January 2025, while the homepage bibliography lists 2024. Its map date now follows the first coauthored arXiv version in May 2024; the bibliography and stable identifiers are preserved.

When editing dates, keep the top-level selected event consistent with the earliest `events` entry. The validator rejects later selections, missing version pins, and unverified authorship fields.

Prefer arXiv links already present in the bibliography and pin the version reviewed. When only partial evidence is available, set `review_status: partial`, explain the boundary in `coverage_note`, and limit claims accordingly. HoliMol, DND, and STGG remain partial reviews. Sources generally exclude OpenReview. The only source exceptions are the OpenReview PDFs for `ram2027diffusion` and `seong2027exfitbench`; their chronology uses the conference notification date, not OpenReview.

## Regenerate and check

After editing canonical YAML:

```bash
uv run python scripts/research_map.py --write-reports
uv run python scripts/research_map.py
uv run python -m unittest discover -s tests -p 'test_research_map.py'
npm run test:research-map
```

Regenerate after changing the homepage members too, because authorship sets the emphasis. The generator updates the analysis, keyword index, homepage list, and domain keys. The read-only validator checks coverage, identifiers, chronology, evidence, source versions, and generated drift.

With the existing local preview running:

```bash
PLAYWRIGHT_CHROMIUM_CHANNEL=chrome npm run check:research-map:browser
```

The browser checker accepts `--url` and `--screenshots`. At six widths it checks that every paper has a station, that entries do not overlap or leave the map, that images load, that the page does not scroll sideways, and that the domain keys filter and stay in view. It also checks the list without JavaScript, and that the header stays in place on Blog and Publications. It does not restart the preview server.
