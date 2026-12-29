"""Draw the Steam, rating-gap, genre and screenshot charts of _posts/2026-12-26-ai-game-fun.md.

Reads scripts/game_fun_stats.json (see compute_game_fun_steam_stats.py).
Usage: python3 scripts/generate_game_fun_charts.py
"""

import json
import pathlib

HERE = pathlib.Path(__file__).resolve().parent
OUT = HERE.parent / "assets/img/blog/game_fun"
D = json.loads((HERE / "game_fun_stats.json").read_text())
PURPLE, AMBER, GRAY, INK, MUTED, GRID, SPINE = "#7A53EC", "#B7791F", "#B9AEC7", "#231533", "#665A75", "#E4DDEC", "#C8BBD8"
NAMES = {"gemini-4-neon": "Gemini 4 Neon", "claude-fable-5-2": "Fable 5.2", "claude-sonnet-5-6": "Sonnet 5.6",
         "claude-opus-5-6": "Opus 5.6", "gemini-4-hydrogen": "Gemini 4 Hydrogen", "claude-haiku-5-5": "Haiku 5.5"}
OPUS = "claude-opus-5-6"


def t(x, y, s, size=13, fill=INK, anchor="start", weight=400):
    return f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{fill}" text-anchor="{anchor}" font-weight="{weight}">{s}</text>'


def rect(x, y, w, h, fill, rx=3, extra=""):
    return f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="{rx}" fill="{fill}" {extra}/>'


def line(x1, y1, x2, y2, stroke, w=1.0, extra=""):
    return f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{stroke}" stroke-width="{w}" {extra}/>'


def save(name, w, h, parts):
    head = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" font-family="Helvetica Neue, Helvetica, Arial, sans-serif">'
            f'<rect width="{w}" height="{h}" fill="#fff"/>')
    (OUT / f"{name}.svg").write_text("\n".join([head, *parts, "</svg>"]) + "\n")


def steam_accuracy():
    o = []
    for i, (lab, c) in enumerate((("Claude", PURPLE), ("Gemini", AMBER), ("My word model", GRAY))):
        o += [f'<circle cx="{156 + i * 92}" cy="16" r="6" fill="{c}"/>', t(167 + i * 92, 20.5, lab, 13, MUTED)]
    st = D["steam"]
    panels = ((150, "All years", f'2,497 games, {st["n_pairs"]:,} pairs', st["all"], "image:"),
              (470, "New releases only", f'461 games, {st["n_new_pairs"]:,} pairs', st["new"], "img:"))
    for x0, title, sub, data, pre in panels:
        X = lambda v: x0 + (v - 50) / 40 * 230
        o += [t(x0, 52, title, 14.5, INK, weight=700), t(x0, 70, sub, 12.5, MUTED)]
        for v in (50, 60, 70, 80, 90):
            o += [line(X(v), 82, X(v), 82 + 7 * 27 + 10, SPINE if v == 50 else GRID, 1.5 if v == 50 else 1), t(X(v), 290, f"{v}%", 12, MUTED, "middle")]
        for j, k in enumerate([*NAMES, "words"]):
            v, (lo, hi) = data["words" if k == "words" else pre + k]
            y = 88 + j * 27 + (8 if k == "words" else 0)
            o.append(rect(X(50), y, X(v) - X(50), 19, GRAY if k == "words" else AMBER if "gemini" in k else PURPLE))
            o += [line(X(lo), y + 9.5, X(hi), y + 9.5, INK, 1.2), t(X(hi) + 6, y + 14, f"{v:.0f}%", 13, INK, weight=700)]
            if x0 == 150:
                o.append(t(140, y + 14, "Trained word model" if k == "words" else NAMES[k], 13, INK, "end"))
    save("steam_accuracy", 760, 300, o)


def fun_gap():
    o = [line(48, 15, 72, 15, PURPLE, 3), t(79, 19.5, "Opus 5.6, with 95% interval", 13, MUTED), line(280, 15, 304, 15, SPINE, 2.5), t(311, 19.5, "Other models", 13, MUTED)]
    steam = [("10–15", "15–20", "20–30", "30–40", "40+"), [{k[6:]: v for k, v in g.items() if k.startswith("image:")} for g in D["steam"]["gap"]]]
    jam = lambda b: [("0.3–0.5", "0.5–0.75", "0.75–1", "1–1.5", "1.5+"), [{k[4:]: v for k, v in g.items() if k.startswith("img:")} for g in D["jam_gap"][b].values()]]
    for x0, title, unit, (labels, pts) in ((48, "Steam", "Gap in % positive reviews", steam), (302, "Ludum Dare", "Gap in fun rating, out of 5", jam("ld_v2")), (556, "Itch.io jams", "Gap in fun rating, out of 5", jam("itch_v2"))):
        X, Y = lambda i: x0 + 14 + i * 40.5, lambda v: 250 - (v - 50) / 50 * 180
        o.append(t(x0, 52, title, 14.5, INK, weight=700))
        for v in range(50, 101, 10):
            o += [line(x0, Y(v), x0 + 190, Y(v), SPINE if v == 50 else GRID, 1.5 if v == 50 else 1), t(x0 - 6, Y(v) + 4, f"{v}%", 11.5, MUTED, "end")]
        band = [f"{X(i):.1f},{Y(p[OPUS][1][1]):.1f}" for i, p in enumerate(pts)] + [f"{X(i):.1f},{Y(p[OPUS][1][0]):.1f}" for i, p in reversed(list(enumerate(pts)))]
        o.append(f'<polygon points="{" ".join(band)}" fill="{PURPLE}" opacity=".13"/>')
        for m in sorted(pts[0], key=lambda m: m == OPUS):
            path = " ".join(f"{X(i):.1f},{Y(p[m][0]):.1f}" for i, p in enumerate(pts))
            o.append(f'<polyline points="{path}" fill="none" stroke="{PURPLE if m == OPUS else SPINE}" stroke-width="{3 if m == OPUS else 1.6}" stroke-linejoin="round"/>')
        for i, p in enumerate(pts):
            v = p[OPUS][0]
            o += [f'<circle cx="{X(i):.1f}" cy="{Y(v):.1f}" r="4.5" fill="{PURPLE}" stroke="#fff" stroke-width="1.3"/>', t(X(i), Y(v) - 11, f"{v:.0f}%", 12.5, INK, "middle", 700), t(X(i), 267, labels[i], 10.5, MUTED, "middle")]
        o.append(t(x0 + 95, 287, unit, 12, MUTED, "middle"))
    save("fun_gap", 760, 298, o)


def steam_genre():
    genres = (("strategy_card_board", "Strategy, cards"), ("rpg", "RPG"), ("puzzle", "Puzzle"), ("action", "Action"), ("roguelike", "Roguelike"), ("simulation", "Simulation"))
    o = []
    for i, (g, lab) in enumerate(genres):
        x = 150 + i * 101
        o.append(t(x + 48, 20, lab, 12.5, MUTED, "middle"))
        for j, m in enumerate(NAMES):
            v = D["steam"]["genre"][g][m]
            a = min(1, max(0, (v - 50) / 31))
            mix = [round(255 + (c - 255) * a ** 1.4) for c in (0x7A, 0x53, 0xEC)]
            o += [rect(x, 32 + j * 33, 97, 29, "#%02X%02X%02X" % tuple(mix), 4), t(x + 48, 51.5 + j * 33, f"{v:.0f}%", 14, "#fff" if a > .72 else INK, "middle", 700)]
    o += [t(140, 51.5 + j * 33, n, 13, INK, "end") for j, n in enumerate(NAMES.values())]
    save("steam_genre", 760, 236, o)


def looks():
    panels = (("better", "The more fun game", "also looks better"), ("same", "Both games look", "about the same"), ("worse", "The more fun game", "looks worse"))
    o = [rect(12, 8, 13, 13, GRAY), t(31, 19, "Reads only the description", 13, MUTED), rect(212, 8, 13, 13, PURPLE), t(231, 19, "Also sees 3 screenshots", 13, MUTED)]
    for i, (k, a, b) in enumerate(panels):
        g, x0 = D["looks"]["ld_v2"][k], 12 + i * 252
        X = lambda v: x0 + v * 2.1
        text, img = g[f"txt:{OPUS}"][0], g[f"img:{OPUS}"][0]
        o += [t(x0, 50, a, 14, INK, weight=700), t(x0, 67, b, 14, INK, weight=700), t(x0 + 228, 67, f'{g["n_pairs"]:,} pairs', 12, MUTED, "end")]
        for y, v, c in ((78, text, GRAY), (106, img, PURPLE)):
            o += [rect(x0, y, v * 2.1, 24, c), t(X(v) + 7, y + 17.5, f"{v:.0f}%", 14.5, INK, "start", 700)]
        d = round(img) - round(text)
        c = "#3C8F63" if d > 0 else "#C7506B"
        o += [line(X(50), 73, X(50), 135, INK, 1.3, 'stroke-dasharray="4 3"'), t(X(50), 149, "50%", 12, MUTED, "middle"),
              t(x0 + 228, 149, f"{'+' if d > 0 else '−'}{abs(d)} points", 13.5, c, "end", 700)]
    save("looks", 760, 158, o)


if __name__ == "__main__":
    steam_accuracy(), fun_gap(), steam_genre(), looks()
