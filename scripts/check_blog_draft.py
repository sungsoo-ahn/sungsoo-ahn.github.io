#!/usr/bin/env python3
"""Check one blog draft against its outline and the author's standing rules.

    python3 scripts/check_blog_draft.py _posts/2026-01-01-slug.md
    python3 scripts/check_blog_draft.py --outline-only .agents/blog-outlines/slug.md

The outline is .agents/blog-outlines/<slug>.md. The older version of the post is
read from origin/main. Exit code 1 means that something is neither fixed nor
accepted in the outline. Words inside figures need tesseract and rsvg-convert;
without them, the report names the figures that were not read. Fetch first, so that
the comparison uses the post that readers see now.
"""

from __future__ import annotations

import argparse
import re
import shutil
import subprocess
import sys
import tempfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUTLINE_DIR = ROOT / ".agents" / "blog-outlines"

INCLUDE_RE = re.compile(r"{%\s*include\s+(?:figure|animation)\.liquid\b(.*?)%}", re.DOTALL)
ATTR_RE = re.compile(r'([\w-]+)="([^"]*)"')
HEADING_RE = re.compile(r"^(#{2,4})\s+(.+?)\s*$", re.MULTILINE)
TABLE_RE = re.compile(r"^\s*\|?\s*:?-{2,}:?\s*(?:\|\s*:?-{2,}:?\s*)+\|?\s*$", re.MULTILINE)
EQUATION_RE = re.compile(r"(?:^|\n)[ \t>]*\$\$(.+?)\$\$[ \t]*(?=\n|$)", re.DOTALL)
REFERENCE_RE = re.compile(r'id="ref-([\w-]+)"')
GUIDE_RE = re.compile(
    r"^(?:how to (?:read|choose|pick|use this)|reading (?:a|the) paper|reading papers|choosing (?:a|the|between)|"
    r"which (?:method|one) should|checklists?|guidelines?|practical (?:tips|advice|guide)|best practices|"
    r"what to look for|what to (?:read|try) next|key takeaways?|takeaways?|cheat ?sheet|"
    r"how (?:the|these|our) (?:figures?|numbers|plots) (?:were|was|are) (?:computed|made|generated))\b",
    re.IGNORECASE,
)
PLACEHOLDER_RE = re.compile(r"^(?:|\.\.\.|…|tbd|todo|\?+|<.*>)$", re.IGNORECASE)
SECTION_FIELDS = ("Needed because", "Gives the reader", "Used later by")
DRAWING_WORDS = set(
    "arrow color colored colour bottom middle dashed dotted circle horizontal vertical stack panel ribbon shaded "
    "darker lighter purple orange yellow separat central begin stage piece distanc".split()
)
KINDS = {"table", "guideline", "term", "figure", "section", "order"}


@dataclass
class Finding:
    kind: str
    name: str
    message: str
    accepted: str = ""


@dataclass
class Outline:
    status: str = ""
    parts: dict[str, str] = field(default_factory=dict)
    sections: list[tuple[int, str, dict[str, str]]] = field(default_factory=list)

    def items(self, part: str) -> list[str]:
        return [m.strip() for m in re.findall(r"(?m)^- (.+(?:\n  +\S.*)*)", self.parts.get(part, ""))]


def norm(text: str) -> str:
    """Compare titles and terms without markup, accents, plurals or case."""
    text = re.sub(r"\{[:#][^}]*\}|<[^>]+>|\$\$?[^$]*\$\$?", "", text).translate(str.maketrans("ôéöü’–—", "oeou'--"))
    return re.sub(r"[^a-z0-9]+", " ", text.lower().replace("'s", "")).strip()


def strip_body(text: str) -> str:
    text = text.split("---", 2)[2] if text.startswith("---") else text
    return re.sub(r"<!--.*?-->", lambda m: " " * len(m.group()), text, flags=re.DOTALL)


def headings(body: str) -> list[tuple[int, str, int, int]]:
    found = [m for m in HEADING_RE.finditer(body)]
    ends = [m.start() for m in found[1:]] + [len(body)]
    return [(len(m[1]), re.sub(r"\s*\{[:#][^}]*\}", "", m[2]), m.start(), end) for m, end in zip(found, ends)]


def section_at(body: str, position: int) -> str:
    return next((t for _, t, a, b in headings(body) if a <= position < b), "the opening")


def figures(body: str) -> list[dict]:
    return [{**dict(ATTR_RE.findall(m[1])), "start": m.start(), "end": m.end()} for m in INCLUDE_RE.finditer(body)]


def prose(text: str) -> str:
    """The words a reader meets in running text: no figures, tables or equations."""
    text = re.sub(r'<p style="color: #666.*?</p>', " ", INCLUDE_RE.sub(" ", text), flags=re.DOTALL)  # author note
    text = EQUATION_RE.sub(" ", text)
    text = re.sub(r"(?m)^\s*\|.*$|^#{1,6} .*$", " ", text)
    return re.sub(r"\$\$?.*?\$\$?|<[^>]+>|\[\^[^\]]+\]", " ", text, flags=re.DOTALL)


# ---------------------------------------------------------------- outline


def read_outline(path: Path) -> Outline:
    text = path.read_text(encoding="utf-8")
    front, body = (text.split("---", 2)[1:]) if text.startswith("---") else ("", text)
    status = re.search(r"(?m)^status:\s*(.+)$", front)
    out = Outline(status[1].strip() if status else "")
    body = re.sub(r"<!--.*?-->", "", body, flags=re.DOTALL)
    chunks = re.split(r"(?m)^## (.+)$", body)
    out.parts = {t.strip(): b.strip() for t, b in zip(chunks[1::2], chunks[2::2])}
    chunks = re.split(r"(?m)^(#{3,4}) (.+)$", out.parts.get("Sections", ""))
    for level, title, text in zip(chunks[1::3], chunks[2::3], chunks[3::3]):
        fields = dict(re.findall(r"(?m)^- ([A-Z][^:\n]+):[ \t]*(.*(?:\n  +\S.*)*)", text))
        out.sections.append((len(level) - 1, title.strip(), fields))
    return out


def check_outline(out: Outline) -> list[Finding]:
    found = []
    for part in ("Main point", "Opening", "Ending"):
        if PLACEHOLDER_RE.match(out.parts.get(part, "")):
            found.append(Finding("outline", part, f'"{part}" is empty'))
    if not out.sections:
        found.append(Finding("outline", "Sections", "no sections are planned"))
    titles = {norm(t): i for i, (_, t, _) in enumerate(out.sections)}
    for i, (_, title, fields) in enumerate(out.sections):
        for name in SECTION_FIELDS:
            if PLACEHOLDER_RE.match(fields.get(name, "").strip()):
                found.append(Finding("outline", title, f'"{title}" does not say: {name}'))
        later = norm(fields.get("Used later by", ""))
        named = [j for t, j in titles.items() if t and re.search(rf"\b{re.escape(t)}\b", later)]
        if later and not re.search(r"\b(ending|main point)\b", later) and not any(j > i for j in named):
            found.append(Finding("outline", title, f'"{title}" is not used by any later section, the main point, or the ending. Could it go?'))
        if GUIDE_RE.match(title):
            found.append(Finding("outline", title, f'"{title}" plans a guideline or production section'))
    open_questions = [q for q in out.items("Questions for the author") if not re.search(r"Answer:\s*\S", q)]
    for q in open_questions:
        found.append(Finding("outline", "question", f"waiting for the author: {q.splitlines()[0]}"))
    if not re.match(r"approved \d{4}-\d{2}-\d{2}\b", out.status):
        found.append(Finding("outline", "status", "the author has not approved this outline yet"))
    return found


# ---------------------------------------------------------------- draft


def check_structure(body: str, out: Outline) -> list[Finding]:
    found = []
    skip = {"references", "appendix"}
    real = [(lv - 1, t) for lv, t, _, _ in headings(body) if lv <= 3 and norm(t) not in skip]
    plan = [(lv - 1, t) for lv, t, _ in out.sections if norm(t) not in skip]
    planned, drafted = [norm(t) for _, t in plan], [norm(t) for _, t in real]
    for _, title in real:
        if norm(title) not in planned:
            found.append(Finding("section", title, f'section "{title}" is not in the outline'))
    for _, title in plan:
        if norm(title) not in drafted:
            found.append(Finding("section", title, f'planned section "{title}" is missing from the draft'))
    a, b = [t for t in planned if t in drafted], [t for t in drafted if t in planned]
    if a != b:
        first = next(x for x, y in zip(b, a) if x != y)
        title = next(t for _, t in real if norm(t) == first)
        found.append(Finding("order", title, f'sections are not in the planned order, starting at "{title}"'))
    return found


def check_guides_and_tables(body: str) -> list[Finding]:
    found = [
        Finding("guideline", t, f'"{t}" reads as a guideline, checklist or production-notes section')
        for _, t, _, _ in headings(body)
        if GUIDE_RE.match(t)
    ]
    for match in TABLE_RE.finditer(body):
        name = section_at(body, match.start())
        found.append(Finding("table", name, f'table in "{name}". Can the one or two contrasts that matter be prose?'))
    return found


def defined_terms(body: str) -> dict[str, tuple[str, int]]:
    """Terms the post itself introduces, by title or bold text, and where."""
    terms: dict[str, tuple[str, int]] = {}
    marks = [(m.start(), m[1]) for m in re.finditer(r"\*\*([^*\n]{4,60}?)[.:]?\*\*", INCLUDE_RE.sub(lambda m: " " * len(m[0]), body))]
    marks += [(a, t) for _, t, a, _ in headings(body)]
    titles = {a for _, _, a, _ in headings(body)}
    for position, name in sorted(marks):
        key = norm(name)
        if position in titles:  # "The Lemma" names a term; bold "the surface" is usually a list label
            key = re.sub(r"^(?:the|an?) ", "", key)
        if 1 <= len(key.split()) <= 4 and len(key) >= 5 and not re.match(r"(introduction|references|appendix|summary|conclusion|background|example|step|the|an?|why|what|how|from|for|to)\b", key):
            terms.setdefault(key, (name.strip(), position))
    return terms


def read_figure(path: Path) -> str | None:
    """Words printed inside a figure, or None if it cannot be read here."""
    if not path.exists():
        return None
    if path.suffix == ".svg":
        text = " ".join(re.findall(r"<text[^>]*>(.*?)</text>", path.read_text(encoding="utf-8", errors="ignore"), re.DOTALL))
        if text.strip():
            return re.sub(r"<[^>]+>", " ", text)
    if not shutil.which("tesseract") or (path.suffix == ".svg" and not shutil.which("rsvg-convert")):
        return None
    with tempfile.TemporaryDirectory() as folder:
        source = path
        if path.suffix == ".svg":
            source = Path(folder) / "figure.png"
            if subprocess.run(["rsvg-convert", "-w", "1800", "-b", "white", "-o", source, path], capture_output=True).returncode:
                return None
        run = subprocess.run(["tesseract", source, "-", "--psm", "11"], capture_output=True, text=True, env={"OMP_THREAD_LIMIT": "1", "PATH": "/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin"})
    return run.stdout if run.returncode == 0 else None


def stem(word: str) -> str:
    return re.sub(r"(?:ies|es|s|ing|ed|ly)$", "", word) if len(word) > 5 else word


def site_vocabulary(root: Path, skip: str) -> set[str]:
    """Word stems used in the prose of at least four other posts: ordinary words here."""
    count: Counter[str] = Counter()
    for post in (root / "_posts").glob("*.md"):
        if post.name != skip:
            count.update({stem(w) for w in norm(prose(strip_body(post.read_text(encoding="utf-8")))).split()})
    return {w for w, n in count.items() if n >= 4}


def check_figures(body: str, out: Outline, root: Path, name: str) -> tuple[list[Finding], list[str]]:
    """Named terms block. Other new words are only notes: many of them are harmless."""
    found, notes = [], []
    figs = figures(body)
    paths = [root / (f.get("still") or f.get("path", "")) for f in figs]
    with ThreadPoolExecutor(4) as pool:
        inside = list(pool.map(read_figure, paths))
    terms, listed = defined_terms(body), set()
    for item in out.items("Terms"):
        names, _, title = item.partition(":")
        place = next((a for _, t, a, _ in headings(body) if norm(t) == norm(title)), None)
        if place is None and title.strip():
            found.append(Finding("outline", names.strip(), f'"{names.strip()}" should be explained in "{title.strip()}", which is not in the draft'))
        for term in names.split(",") if place is not None else []:
            terms[norm(term)] = (term.strip(), place)
            listed.add(norm(term))
    common = site_vocabulary(root, name)
    whole = {stem(w) for w in norm(prose(body)).split()}
    previous_end = 0
    for i, (fig, text) in enumerate(zip(figs, inside)):
        label = Path(fig.get("path", "?")).stem
        if text is None:
            notes.append(f"figure {label} could not be read by the script, look at it yourself")
        shown = norm(f"{text or ''} {fig.get('caption', '')}")
        read = norm(prose(body[: fig["start"]]))
        for key, (term, position) in terms.items():
            met = key not in listed and re.search(rf"\b{re.escape(key)}s?\b", read)
            if position > fig["end"] and not met and re.search(rf"\b{re.escape(key)}s?\b", shown):
                found.append(Finding("term", f"{label}: {term}", f'figure {label} shows "{term}" before the text introduces it in "{section_at(body, position)}"'))
        before = {stem(w) for w in read.split()}
        fresh = []
        for word in dict.fromkeys(shown.split()):
            s = stem(word)
            # Only words the post uses somewhere: this drops misread letters.
            if len(word) >= 6 and word.isalpha() and s not in before and s not in common and s in whole and s not in DRAWING_WORDS:
                fresh.append(word)
        if fresh:
            notes.append(f"figure {label} is the first place these words appear: {', '.join(fresh)}")
        following = figs[i + 1]["start"] if i + 1 < len(figs) else len(body)
        around = prose(body[max(previous_end, fig["start"] - 1500) : fig["start"]]) + prose(body[fig["end"] : min(following, fig["end"] + 1500)])
        if len(around.split()) < 60:
            found.append(Finding("figure", label, f"figure {label} has fewer than 60 words of text around it to explain it"))
        previous_end = fig["end"]
    return found, notes


def check_dropped(old: str, body: str, out: Outline) -> list[Finding]:
    """Everything in the older version that the draft lost without saying so."""
    listed = [(norm(i.split(":")[0].split("->")[0]), i) for i in out.items("Removed from the current post")]
    told = lambda *names: any(key and key in map(norm, names) for key, item in listed if ":" in item or "->" in item)
    found = []
    now = {norm(t) for _, t, _, _ in headings(body)}
    covered = []
    parent = ""
    for level, title, a, b in headings(old):
        parent = title if level == 2 else parent
        if told(title, parent):
            covered.append((a, b))
        elif norm(title) not in now:
            found.append(Finding("dropped", title, f'section "{title}" is gone'))
            covered.append((a, b))
    loose = lambda p: not any(a <= p < b for a, b in covered)
    have = {Path(f.get("path", "")).stem for f in figures(body)}
    for f in figures(old):
        name = Path(f.get("path", "")).stem
        if name not in have and not told(name):
            found.append(Finding("dropped", name, f"figure {name} is gone (it was in \"{section_at(old, f['start'])}\")"))
    squeeze = lambda e: re.sub(r"\s|\\[,;!]|\\quad|[.,]$", "", e)
    kept = {squeeze(m[1]) for m in EQUATION_RE.finditer(body)}
    lost = Counter(section_at(old, m.start(1)) for m in EQUATION_RE.finditer(old) if squeeze(m[1]) not in kept and loose(m.start(1)))
    for title, n in lost.items():
        if not told(f"equations in {title}"):
            found.append(Finding("dropped", f"equations in {title}", f'{n} displayed equation{"s" * (n > 1)} from "{title}" changed or gone'))
    gone = sorted(set(REFERENCE_RE.findall(old)) - set(REFERENCE_RE.findall(body)))
    gone = [r for r in gone if not told(f"reference {r}")]
    if gone:
        found.append(Finding("dropped", "references", f"references gone: {', '.join(gone)}"))
    return found


def apply_exceptions(found: list[Finding], out: Outline) -> list[str]:
    """An exception reads '- kind: name: reason'. One without a reason is refused."""
    problems = []
    for item in out.items("Accepted exceptions"):
        parts = [p.strip() for p in item.split(":", 1)]
        kind, rest = parts[0].lower(), parts[1] if len(parts) > 1 else ""
        hits = [f for f in found if f.kind == kind and rest.lower().startswith(f.name.lower())]
        reason = rest[len(hits[0].name) :].lstrip(" :") if hits else ""
        if kind not in KINDS or not hits:
            problems.append(f"exception matches nothing now, remove it: {item}")
        elif not reason:
            problems.append(f"exception has no reason: {item}")
        else:
            for f in hits:
                f.accepted = reason
    return problems


def old_version(post: Path, base: str, root: Path) -> str | None:
    run = subprocess.run(["git", "-C", str(root), "show", f"{base}:_posts/{post.name}"], capture_output=True, text=True)
    return run.stdout if run.returncode == 0 else None


def check_draft(text: str, old: str | None, out: Outline | None, root: Path, name: str) -> tuple[list[Finding], list[str], list[str]]:
    body, plan = strip_body(text), out or Outline()
    found = check_outline(plan) + check_structure(body, plan) if out else [Finding("outline", "missing", "this post has no outline")]
    found += check_guides_and_tables(body)
    more, notes = check_figures(body, plan, root, name)
    found += more
    if old:
        found += check_dropped(strip_body(old), body, plan)
    return found, notes, apply_exceptions(found, plan)


def report(found: list[Finding], notes: list[str], problems: list[str]) -> int:
    titles = {
        "outline": "Outline", "section": "Sections against the outline", "order": "Sections against the outline",
        "guideline": "Guideline sections and tables", "table": "Guideline sections and tables",
        "term": "Words in figures that the reader has not met", "figure": "Figures without an explanation",
        "dropped": "Content that disappeared",
    }  # fmt: skip
    open_items = [f for f in found if not f.accepted]
    for title in dict.fromkeys(titles.values()):
        group = [f for f in open_items if titles[f.kind] == title]
        if group:
            print(f"\n{title}")
            for f in group:
                print(f"- {f.message}")
    if problems:
        print("\nException list")
        for p in problems:
            print(f"- {p}")
    accepted = [f for f in found if f.accepted]
    if accepted:
        print("\nAccepted by the author")
        for f in accepted:
            print(f"- {f.message} ({f.accepted})")
    if notes:
        print("\nWorth a look, not blocking")
        for note in notes:
            print(f"- {note}")
    total = len(open_items) + len(problems)
    print(f"\n{total} open item{'s' * (total != 1)}." if total else "\nAll fixed checks pass.")
    return 1 if total else 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("path", type=Path)
    parser.add_argument("--outline-only", action="store_true", help="the path is an outline; check only the plan")
    parser.add_argument("--outline", type=Path)
    parser.add_argument("--base", default="origin/main", help="git ref of the version readers have now")
    args = parser.parse_args(argv)
    if args.outline_only:
        return report(check_outline(read_outline(args.path)), [], [])
    root = args.path.resolve().parents[1]
    slug = re.sub(r"^\d{4}-\d{2}-\d{2}-", "", args.path.stem)
    plan = args.outline or root / ".agents" / "blog-outlines" / f"{slug}.md"
    out = read_outline(plan) if plan.exists() else None
    git = ["git", "-C", str(root)]
    span = ["--format=%h %s", f"HEAD..{args.base}", "--", f"_posts/{args.path.name}"]
    newer = subprocess.run([*git, "log", *span], capture_output=True, text=True).stdout.splitlines()
    base = args.base
    if newer:  # compare with what this branch started from, and ask for the merge separately
        base = subprocess.run([*git, "merge-base", "HEAD", base], capture_output=True, text=True).stdout.strip()
    old = old_version(args.path, base, root)
    found, notes, problems = check_draft(args.path.read_text(encoding="utf-8"), old, out, root, args.path.name)
    if newer:
        found.append(Finding("dropped", "newer version", f"{args.base} has {len(newer)} newer change(s) to this post that this branch lacks, bring them in first: {newer[0]}"))
    return report(found, notes, problems)


if __name__ == "__main__":
    sys.exit(main())
