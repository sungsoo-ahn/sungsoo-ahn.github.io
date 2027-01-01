# Blog content

Start a new post or a change of structure with
[blog-outline](../.agents/skills/blog-outline/SKILL.md). Use
[blog-writing](../.agents/skills/blog-writing/SKILL.md) for prose and
[lecture-adaptation](../.agents/skills/lecture-adaptation/SKILL.md) when a deck
is authoritative. Figure work uses
[blog-figures](../.agents/skills/blog-figures/SKILL.md).

## Publication requirements

- Keep the filename date and publication `date` aligned. Every post edit,
  including a small correction, updates `last_updated` to today's date.
- Use `authors` even for one author. Preserve author identities and attribution.
- Set `selected: true` only when human curation requests it.
- The index groups posts by category, newest first. Preserve intentional series metadata; do not add
  reading-path or roadmap blocks as an automatic finishing step.
- Begin with a brief reader-facing author note. Include context or source
  attribution that helps the reader; keep production and audit details internal.

For new posts or metadata changes, read the
[frontmatter reference](../.agents/skills/blog-writing/references/post-frontmatter.md).
For math, HTML, tables, footnotes, or figure includes, read the
[Jekyll rendering reference](../.agents/skills/site-validation/references/jekyll-rendering.md).

## Posts hosted elsewhere

A group member's post on another site gets a stub here that redirects to it.
Copy [the TalkFold stub](2026-12-30-talkfold.md): `redirect` is the original
URL, `external_site` is the name shown in place of the reading time, and
`authors` lists the authors named on the original. Do not copy the article.

## Incomplete posts

For an unlisted work in progress, retain the post in `_posts/` and add the
`incomplete` tag together with `draft: true`, `sitemap: false`, and
`noindex: true`. The tag groups it at `/blog/incomplete/`; the draft flag
excludes it from public listings, search, and the normal Atom feed. Direct URLs
remain readable, so this is not access control. Do not use `published: false`,
which would also remove the preview page from normal builds.

When ready to publish, remove the `incomplete` tag and those three visibility
overrides, update `last_updated`, and validate. Avoid `--drafts` for public
builds: the feed plugin deliberately includes drafts in that mode.

## House references

- [Fokker–Planck](2026-02-04-fokker-planck-equation.md): compact intuition and derivation.
- [Spherical equivariant layers](2026-02-02-spherical-equivariant-layers.md):
  longer foundations-to-architecture argument.

Use these as examples of depth, voice, and equation-to-explanation rhythm when
creating a tutorial or doing a substantial revision. They do not impose a word
count or require rereading for a typo. An authoritative source deck determines
scientific scope and order.

Each cited paper needs a corresponding References entry. Verify cross-links
against their actual targets and use section names rather than section numbers.
Lecture-derived articles should read as coherent arguments; omit course
logistics, agendas, exercises, and other classroom scaffolding unless requested.

Store figure assets under `assets/img/blog/`. Keep provenance with scripts or
manifests, and put concise verified attribution in captions. Figure creation,
extraction, and styling procedures belong in the figure and lecture skills.

Run `python3 scripts/validate_blog.py` before completing post changes.
