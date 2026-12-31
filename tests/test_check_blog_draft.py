import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import check_blog_draft as check  # noqa: E402

FILLER = "The bead moves in small random steps and we follow its position over time. " * 6
FIGURE = '{% include figure.liquid path="assets/img/blog/bowl.svg" caption="CAPTION" %}\n\n'
POST = "---\ntitle: T\n---\n\n## Introduction\n\n" + FILLER + "\n\n"
PLAN = """---
status: approved 2026-12-31
---

## Main point

Noise adds a term to the chain rule.

## Opening

Diffusion models use noise.

## Ending

The extra term is the curvature.

## Sections

### Introduction

- Needed because: the reader uses diffusion models
- Gives the reader: the question
- Used later by: The Lemma

### The Lemma

- Needed because: the chain rule failed
- Gives the reader: the corrected rule
- Used later by: main point
"""


class Case(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        (self.root / "_posts").mkdir()
        images = self.root / "assets/img/blog"
        images.mkdir(parents=True)
        (images / "bowl.svg").write_text("<svg><text>mean height</text></svg>")

    def plan(self, text=PLAN):
        path = self.root / "outline.md"
        path.write_text(text)
        return check.read_outline(path)

    def run_draft(self, body, old=None, plan=PLAN):
        found, notes, problems = check.check_draft(POST + body, old, self.plan(plan), self.root, "x.md")
        return [f for f in found if not f.accepted], notes, problems

    def kinds(self, *args, **kwargs):
        return [f.kind for f in self.run_draft(*args, **kwargs)[0]]


class DraftChecks(Case):
    def test_clean_draft_passes(self):
        self.assertEqual(self.run_draft("## The Lemma\n\n" + FILLER), ([], [], []))

    def test_term_in_figure_before_its_definition(self):
        early = FIGURE.replace("CAPTION", "The lemma predicts the height.") + FILLER + "\n\n## The Lemma\n\n" + FILLER
        self.assertEqual(self.kinds(early), ["term"])
        late = "## The Lemma\n\n" + FILLER + "\n\n" + FIGURE.replace("CAPTION", "The lemma predicts the height.")
        self.assertEqual(self.kinds(late), [])

    def test_author_note_does_not_count_as_introducing_a_term(self):
        note = '<p style="color: #666; font-size: 0.9em; margin-bottom: 1.5em;">This post is about the lemma.</p>\n\n'
        body = note + FIGURE.replace("CAPTION", "The lemma.") + FILLER + "\n\n## The Lemma\n\n" + FILLER
        self.assertEqual(self.kinds(body), ["term"])

    def test_planned_term_blocks_even_if_the_word_was_used(self):
        plan = PLAN + "\n## Terms\n\n- drift, mean height: The Lemma\n"
        body = "The mean height matters.\n\n" + FIGURE + FILLER + "\n\n## The Lemma\n\n" + FILLER
        self.assertEqual(self.kinds(body, plan=plan), ["term"])

    def test_guideline_section_and_table(self):
        body = "## The Lemma\n\n" + FILLER + "\n\n| a | b |\n|---|---|\n| 1 | 2 |\n\n## Reading a Paper on Noise\n\n" + FILLER
        self.assertCountEqual(self.kinds(body), ["section", "guideline", "table"])

    def test_exception_needs_a_reason_and_a_match(self):
        body = "## The Lemma\n\n" + FILLER + "\n\n| a | b |\n|:--|--:|\n| 1 | 2 |\n"
        accepted = PLAN + "\n## Accepted exceptions\n\n- table: The Lemma: the author asked for it\n"
        self.assertEqual(self.run_draft(body, plan=accepted), ([], [], []))
        bare = PLAN + "\n## Accepted exceptions\n\n- table: The Lemma\n"
        found, _, problems = self.run_draft(body, plan=bare)
        self.assertEqual(([f.kind for f in found], len(problems)), (["table"], 1))
        stale = PLAN + "\n## Accepted exceptions\n\n- table: The Lemma: the author asked for it\n"
        self.assertEqual(len(self.run_draft("## The Lemma\n\n" + FILLER, plan=stale)[2]), 1)

    def test_sections_follow_the_outline(self):
        self.assertEqual(self.kinds("## Extra\n\n" + FILLER), ["section", "section"])
        swapped = "---\n---\n\n## The Lemma\n\n" + FILLER + "\n\n## Introduction\n\n" + FILLER
        found, _, _ = check.check_draft(swapped, None, self.plan(), self.root, "x.md")
        self.assertEqual([f.kind for f in found], ["order"])

    def test_dropped_content_must_be_listed(self):
        old = POST + "## The Lemma\n\n" + FILLER + "\n\n$$\na = b\n$$\n\n## The Graph\n\n" + FIGURE + '<span id="ref-ito1944"></span>\n\n$$c = d$$\n'
        body = "## The Lemma\n\n" + FILLER
        names = [f.name for f in self.run_draft(body, old)[0]]
        self.assertEqual(names, ["The Graph", "bowl", "equations in The Lemma", "references"])
        told = PLAN + "\n## Removed from the current post\n\n- The Graph: moved to another post\n- bowl: moved with it\n- equations in The Lemma: stated in words\n- reference ito1944: moved with it\n"
        self.assertEqual(self.kinds(body, old, told), [])
        self.assertIn("The Graph", [f.name for f in self.run_draft(body, old, PLAN + "\n## Removed from the current post\n\n- The Graph\n")[0]])

    def test_figure_without_explanation(self):
        body = "## The Lemma\n\n" + FILLER + "\n\n" + FIGURE + FIGURE.replace("bowl", "other")
        self.assertIn("figure", self.kinds(body))


class OutlineChecks(Case):
    def messages(self, text):
        return " ".join(f.message for f in check.check_outline(self.plan(text)))

    def test_needs_approval_and_answers(self):
        self.assertIn("not approved", self.messages(PLAN.replace("approved 2026-12-31", "proposed")))
        asked = PLAN + "\n## Questions for the author\n\n- Which test is the main one? Proposed: A.\n  Answer:"
        self.assertIn("waiting for the author", self.messages(asked))
        self.assertEqual(self.messages(asked + " B\n"), "")

    def test_section_that_nothing_uses(self):
        self.assertIn("Could it go?", self.messages(PLAN.replace("Used later by: The Lemma", "Used later by: nothing")))
        self.assertIn("does not say: Needed because", self.messages(PLAN.replace("Needed because: the chain rule failed", "Needed because: ...")))


if __name__ == "__main__":
    unittest.main()
