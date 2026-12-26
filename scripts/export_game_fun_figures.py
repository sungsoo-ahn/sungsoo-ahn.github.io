"""Export the figures of _posts/2026-12-26-ai-game-fun.md in the site palette.

Source: docs/game_fun_findings_report_v4_print.html in the autoresearch-autobattler
project, whose charts are drawn from results/report_v3_stats.json.
The Pawn Patron screenshots come from the creator's Ludum Dare 59 page (node 424583),
https://theatrejs.github.io/ludum-dare-59, and need ImageMagick to join.

Usage: python3 scripts/export_game_fun_figures.py path/to/game_fun_findings_report_v4_print.html
"""

import base64
import html
import pathlib
import re
import subprocess
import sys
import tempfile

OUT = pathlib.Path(__file__).resolve().parent.parent / "assets/img/blog/game_fun"
FIGURES = {
    "LLMs agree with people": "research_vs_games",
    "Opus 5.6 leads": "model_accuracy",
    "Accuracy climbs": "fun_gap",
    "Opus finds the fun": "looks",
    "Accuracy by year": "by_year",
    "Models judge fun": "fun_vs_popularity",
}
PALETTE = {
    "#1f63b5": "#7A53EC", "#d9601f": "#B7791F", "#a3aab5": "#B9AEC7", "#17202c": "#231533",
    "#5a6573": "#665A75", "#e3e7ec": "#E4DDEC", "#bcc3cc": "#C8BBD8",
}


def main(report: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for figure in re.findall(r"<figure.*?</figure>", pathlib.Path(report).read_text(), re.S):
        match = re.search(r'class="ft">(.*?)</div>', figure)
        title = html.unescape(match[1]) if match else ""
        for prefix, name in FIGURES.items():
            if title.startswith(prefix):
                svg = re.search(r"<svg.*?</svg>", figure, re.S)[0]
                w, h = map(float, re.search(r'viewBox="0 0 (\S+) (\S+)"', svg).groups())
                box = f'x="-16" y="-14" width="{w + 32:g}" height="{h + 28:g}"'
                head = (
                    f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="-16 -14 {w + 32:g} {h + 28:g}" '
                    f'font-family="Helvetica Neue, Helvetica, Arial, sans-serif"><rect {box} fill="#fff"/>'
                )
                svg = re.sub(r"<svg[^>]*>", head, svg, count=1)
                svg = re.sub(r" \[\d\]</text>", "</text>", svg)  # report reference numbers
                for old, new in PALETTE.items():
                    svg = svg.replace(old, new)
                (OUT / f"{name}.svg").write_text(svg + "\n")
        if "Pawn Patron" in title:
            with tempfile.TemporaryDirectory() as tmp:
                shots = []
                for i, (ext, data) in enumerate(re.findall(r'data:image/(\w+);base64,([^"]+)', figure)):
                    shots.append(f"{tmp}/{i}.{ext}")
                    pathlib.Path(shots[-1]).write_bytes(base64.b64decode(data))
                subprocess.run(
                    ["magick", *shots, "-resize", "x400", "-bordercolor", "white", "-border", "4",
                     "+append", "-quality", "88", str(OUT / "pawn_patron.jpg")], check=True)


if __name__ == "__main__":
    main(sys.argv[1])
