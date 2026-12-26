"""Draw the automated game design loop for _posts/2026-12-26-ai-game-fun.md.

The three spot illustrations are AI-generated (see README_game_fun_loop.md);
cards, arrows and labels are vectors in the site palette. Needs ImageMagick.

Usage: python3 scripts/generate_game_fun_loop.py
"""

import base64
import pathlib
import subprocess

DIR = pathlib.Path(__file__).resolve().parent.parent / "assets/img/blog/game_fun"
SPOTS = pathlib.Path(__file__).resolve().parent / "game_fun_loop_spots.jpg"
PURPLE, STRONG, INK, MUTED, SPINE, LIGHT = "#7A53EC", "#5B3A8C", "#231533", "#665A75", "#C8BBD8", "#F2EDFF"
CARD_W, CARD_H, TOP = 318, 418, 34
CARDS = [  # x, crop of the spot sheet (x, y, w, h), title, two lines of text
    (14, (22, 146, 396, 432), "1. Generate", "An LLM invents and", "builds small games"),
    (441, (462, 146, 334, 432), "2. Judge", "An LLM predicts how", "fun each game is"),
    (868, (806, 134, 470, 444), "3. Play", "People play the best", "ones and rate them"),
]


def text(x, y, s, size, fill=INK, weight=400):
    return f'<text x="{x}" y="{y}" font-size="{size}" fill="{fill}" font-weight="{weight}" text-anchor="middle">{s}</text>'


def spot(crop):
    x, y, w, h = crop
    data = subprocess.run(["magick", str(SPOTS), "-crop", f"{w}x{h}+{x}+{y}", "+repage",
                           "-quality", "90", "jpg:-"], check=True, capture_output=True).stdout
    return base64.b64encode(data).decode()


def arrow(path):
    return f'<path d="{path}" fill="none" stroke="{PURPLE}" stroke-width="5" stroke-linecap="round" marker-end="url(#a)"/>'


out = [
    '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1200 570" font-family="Helvetica Neue, Helvetica, Arial, sans-serif">',
    f'<defs><marker id="a" viewBox="0 0 10 10" refX="6" refY="5" markerWidth="4.2" markerHeight="4.2" orient="auto"><path d="M0 0L10 5L0 10z" fill="{PURPLE}"/></marker></defs>',
    '<rect width="1200" height="570" fill="#fff"/>',
]
for i, (x, crop, title, a, b) in enumerate(CARDS):
    mid, focus = x + CARD_W / 2, i == 1
    out.append(f'<rect x="{x}" y="{TOP}" width="{CARD_W}" height="{CARD_H}" rx="22" fill="#fff" stroke="{PURPLE if focus else SPINE}" stroke-width="{5 if focus else 2.5}"/>')
    out.append(f'<image x="{x + 16}" y="{TOP + 22}" width="{CARD_W - 32}" height="258" preserveAspectRatio="xMidYMid meet" href="data:image/jpeg;base64,{spot(crop)}"/>')
    out += [text(mid, TOP + 322, title, 31, STRONG if focus else INK, 700), text(mid, TOP + 359, a, 23, MUTED), text(mid, TOP + 389, b, 23, MUTED)]
    if focus:
        out += [f'<rect x="{mid - 66}" y="{TOP - 20}" width="132" height="40" rx="20" fill="{PURPLE}"/>', text(mid, TOP + 8, "This post", 23, "#fff", 700)]
for x, a, b in ((332, "many", "games"), (759, "the best", "ones")):
    out += [arrow(f"M{x + 14} 236H{x + 88}"), text(x + 54.5, 180, a, 23, INK, 700), text(x + 54.5, 207, b, 23, INK, 700)]
low = TOP + CARD_H
out += [
    arrow(f"M1027 {low + 12}V{low + 34}Q1027 {low + 58} 1003 {low + 58}H664Q640 {low + 58} 640 {low + 34}V{low + 20}"),
    arrow(f"M560 {low + 12}V{low + 34}Q560 {low + 58} 536 {low + 58}H197Q173 {low + 58} 173 {low + 34}V{low + 20}"),
    text(833, low + 95, "ratings keep the judge honest", 23, INK, 700),
    text(367, low + 95, "scores guide the next games", 23, INK, 700),
    "</svg>",
]
(DIR / "loop.svg").write_text("\n".join(out) + "\n")
