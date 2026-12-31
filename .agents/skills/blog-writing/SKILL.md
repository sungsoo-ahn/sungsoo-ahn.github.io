---
name: blog-writing
description: Write, revise, or humanize technical blog prose and mathematical explanations for this site. Use for articles and editorial reviews, not metadata-only edits or general coding tasks.
---

# Technical blog writing

Write around the reader's question and the author's actual argument. Preserve
the requested scope, source authority, and existing technical meaning.

## Voice and depth

Prefer direct claims, concrete mechanisms, consistent terminology, and natural
paragraphs. Sentence length, punctuation, and active voice are editorial
preferences; preserve a longer sentence, passive construction, or contrast when
it makes the meaning clearer. Use STE-inspired clarity without claiming formal
standard compliance.

Explain non-obvious reasoning. Define unfamiliar terms and notation at the point
of need, show consequential derivation steps, and distinguish evidence,
assumptions, approximations, and proof. Depth follows the reader's needs rather
than a word count, figure quota, or fixed section template.

Tutorials are gentle introductions to a field, not surveys or manuals. Do not add
sections that tell readers how to read papers, choose a method, or work through a
checklist. State the insight behind such advice where the argument needs it.

Treat a table as a warning sign. A table that catalogs methods, lists key
concepts, or compares options usually means that the text has turned into a
survey; write the one or two contrasts that matter as prose. A table can stay
when the author asks for it, when it restates something the reader has just
worked out, or when it holds measured numbers in an appendix.

Use the author's supplied samples before generic style advice. Keep uncertainty
and judgment where the source supports them. Do not invent opinions, anecdotes,
examples presented as observations, or facts to make the voice more personal.

## Load the relevant detail

- For a new post, or a revision that adds, removes, moves or merges sections,
  start with [blog-outline](../blog-outline/SKILL.md). Do not draft before the
  author has approved the outline.
- For a substantial rewrite or a request to humanize/remove slop, read
  [editorial review](references/editorial-review.md).
- For a mathematical tutorial or a substantial derivation revision, read the
  [mathematical tutorial contract](references/mathematical-tutorial-contract.md).
- For new posts or metadata changes, read
  [post frontmatter](references/post-frontmatter.md).
- For rendered math, HTML, tables, footnotes, or figure includes, read
  [Jekyll rendering](../site-validation/references/jekyll-rendering.md).
- For a deck-authoritative adaptation, use
  [lecture-adaptation](../lecture-adaptation/SKILL.md). It owns coverage and order.
- For creating or revising figures, use [blog-figures](../blog-figures/SKILL.md).

A small wording correction does not need the full review workflow.

## Evidence and completion

Keep claims, equations, quotations, citations, and links traceable to the input
or checked sources. Add cited works to References as they enter the text. Verify
the content of cross-references, not just that their targets exist.

For a substantial revision, review argument and voice once, then compare the
result with the source for lost or added claims. Fix remaining concrete defects;
do not create an open-ended sequence of stylistic rewrites.

Then run the fixed checks in [blog-outline](../blog-outline/SKILL.md) and resolve
every open item before showing the draft.

Follow [_posts/AGENTS.md](../../../_posts/AGENTS.md) for publication metadata.
If the user asks for pasted prose, return that prose. If editing repository
files, provide a brief completion report with the paths and checks performed.
