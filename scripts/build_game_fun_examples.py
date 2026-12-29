"""Print the example cards in _posts/2026-12-26-ai-game-fun.md and write their screenshot strips.

Reads the masked inputs, human ratings and Opus 5.6 (low effort) scores from the
autoresearch-autobattler project. Card text is a short summary written for the post, not the description the model reads.
Screenshots belong to the games' creators, credited in the post. Needs ImageMagick.

Usage: python3 scripts/build_game_fun_examples.py path/to/autoresearch-autobattler
"""

import json
import pathlib
import subprocess
import sys

OUT = pathlib.Path(__file__).resolve().parent.parent / "assets/img/blog/game_fun"
PAIRS = {
    "steam": ("steam_v2", "rating", "{:.0f}%", [("st_5538620", "Game A"), ("st_5641330", "Game B")]),
    "jam": ("ld_v2", "score", "{:.2f}", [("ld52_319720", "Game C"), ("ld52_318894", "Game D")]),
}
SUMMARIES = {
    "Game A": "An online multiplayer shooter about pigeons. You play an undercover pigeon agent, and you try to find the other agents before they find you.",
    "Game B": "A five-against-five team battle game set in Japan's Sengoku era. You pick a warlord, buy items, and push toward the enemy base with your team.",
    "Game C": "You are a vampire at a village festival, and you collect as much blood as you can before sunrise. Heroes are worth more, but farmers are easier.",
    "Game D": "You are a farmer in a cold, dark village, and you pick tomatoes before the time runs out. It has seven levels that get harder.",
}


def pair(root, name):
    bench, field, fmt, games = PAIRS[name]
    load = lambda p: json.loads((root / p).read_text())
    inputs, labels = load(f"benchmarks/{bench}/inputs.json"), load(f"benchmarks/{bench}/labels.json")
    scores = load(f"results/{bench}/claude-opus-5-6-low__image.json")
    cards = []
    for key, label in games:
        slug = f"example_{label[-1].lower()}"
        shots = [str(root / p) for p in inputs[key]["images"]]
        subprocess.run(["magick", *shots, "-resize", "480x270^", "-gravity", "center", "-extent", "480x270",
                        "-bordercolor", "white", "-border", "3", "+append", "-quality", "86", str(OUT / f"{slug}.jpg")], check=True)
        cards.append(
            f'<div class="gf-card"><div class="gf-name">{label}</div>'
            f'<img src="/assets/img/blog/game_fun/{slug}.jpg" alt="Three gameplay screenshots of {label}." loading="lazy" data-zoomable>'
            f'<div class="gf-text">{SUMMARIES[label]}</div>'
            f'<div class="gf-scores"><div>Players<b>{fmt.format(labels[key][field])}</b></div>'
            f'<div>Opus 5.6<b class="gf-ai">{fmt.format(scores[key]["score"] + 1e-9)}</b></div></div></div>')
    return '<div class="gf-pair">\n' + "\n".join(cards) + "\n</div>"


if __name__ == "__main__":
    for name in PAIRS:
        print(f"<!-- {name} -->\n{pair(pathlib.Path(sys.argv[1]).expanduser(), name)}\n")
