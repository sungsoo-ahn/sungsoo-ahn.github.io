---
name: blog-outline
description: Plan a blog post with the author before drafting it, and check the finished draft against that plan. Use for new posts and for revisions that add, remove, move or merge sections; not for wording, typo or single-figure edits.
---

# Outline first, then fixed checks

The order of the ideas and the main point are the author's decisions. Get them
right on one page, before there is a draft to rewrite.

## 1. Write the outline

Copy [the template](references/outline-template.md) to
`.agents/blog-outlines/<slug>.md`, where the slug is the post's file name without
the date. For a revision, first list the sections of the current post, so that
every one of them is either in the plan or under "Removed from the current post".

- **Main point:** one sentence that could be wrong. A topic is not a main point.
- **Opening:** start from why the reader should care, then the most basic object.
  Do not open with a definition, or with a figure that needs later ideas.
- **Each section:** name the question that the text before it has raised, and the
  later section that needs its result. If nothing raises it, move it. If nothing
  needs it, cut it. A heading phrased as a question does not count as a reason.
- **Standard results:** state them with a citation. Plan a derivation only where a
  later step needs it.
- **New work:** say what the author made or measured, and give it a section before
  its results appear.
- **Figures:** this author likes rich figures and animations. For each section, ask
  whether a picture carries the idea better than text, and which equation or
  example it belongs to. Leave it out where it would only decorate.
- **Terms:** list each technical word or unit that figures will show, with the
  section that explains it.
- **Length:** the whole outline should take the author two minutes to read.

## 2. Ask the author

Put at most five questions under "Questions for the author", and only ones whose
answer would change the structure. Give your own proposed answer with each, so
that the author can simply agree.

Always ask where the story should start, and offer two starts that lead to
different section orders, each with its first three sections in one line. For
example, one start from an application and one from something the reader already knows.
A choice between two pictures of the same start does not count.

The other usual questions are:

- What is the one thing a reader should remember?
- Which experiment, dataset or example is the main one? Do not infer this from a
  report or from which one has the best result.
- What here is the author's own new work, and what is known?
- What should be left out?

Run `python3 scripts/check_blog_draft.py --outline-only .agents/blog-outlines/<slug>.md`
and fix everything except the open questions and the approval. Then show the
author the main point, opening, section list with one line each, ending, planned
removals and questions, in the conversation. Stop there.

Only the author can approve. When they do, write their answers after `Answer:`
and set `status: approved YYYY-MM-DD`. If a later request changes the structure,
change the outline first. That request is itself the approval for its change.

## 3. Draft, then check

Draft with [blog-writing](../blog-writing/SKILL.md) and
[blog-figures](../blog-figures/SKILL.md). Then run

```bash
git fetch
python3 scripts/check_blog_draft.py _posts/YYYY-MM-DD-slug.md
```

It reports sections that differ from the outline, guideline sections, tables,
terms that a figure shows before the text explains them, figures with almost no
text around them, and anything the older version had that is now gone.

Fix each open item, or record it in the outline with the author's reason:

- Under "Accepted exceptions": `- table: The tube: measured values, asked for by the author`
- Under "Removed from the current post": `- Old section: reason`, or
  `- Old title -> New title` for a rename.

Do not invent a reason to silence a check. If the author has not said, ask.
"Worth a look" notes do not block, but read them: they often name a word the
reader meets first in a figure.

The checks cannot judge whether a section is well motivated or a figure is clear.
Read for that yourself, and report open doubts together with the draft.

## 4. Report

Show the draft with a short list: what follows the outline, what was removed, and
each accepted exception. Commit the outline together with the post, since the
repository is public and an outline reveals unpublished plans.
