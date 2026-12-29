"""Draw the dataset overview of _posts/2026-12-26-ai-game-fun.md: one row of player-rating histograms.

Reads benchmarks/*/labels.json in the autoresearch-autobattler project. Bar heights are the share of games
in each of 20 equal bins, on one common vertical scale.
Usage: python3 scripts/generate_game_fun_datasets.py path/to/autoresearch-autobattler
"""

import json
import math
import pathlib
import statistics
import sys

from generate_game_fun_charts import GRAY, INK, MUTED, PURPLE, SPINE, line, rect, save, t

PANELS = (  # folder, rating field, scale, name, what people rated, number format, color
    ("steam_v2", "rating", (0, 100), "Steam", "% positive reviews", "{:.0f}%", PURPLE),
    ("ld_v2", "score", (1, 5), "Ludum Dare", "Fun rating", "{:.1f}", PURPLE),
    ("itch_v2", "score", (1, 5), "Itch.io jams", "Enjoyment or fun", "{:.1f}", PURPLE),
    ("ifcomp_2026_v2", "average_score", (1, 10), "Interactive fiction", "Judge score", "{:.1f}", GRAY),
    ("grid_rules_v2", "post", (0, 100), "Board games", "Fun after playing", "{:.0f}", GRAY),
)
BINS, W, STEP, TOP, HEIGHT = 20, 128, 152, 84, 84


def main(root):
    data = []
    for folder, field, (lo, hi), *_ in PANELS:
        values = [g[field] for g in json.loads((root / "benchmarks" / folder / "labels.json").read_text()).values()]
        assert all(lo <= v <= hi for v in values)
        counts = [0] * BINS
        for v in values:
            counts[max(0, math.ceil((v - lo) / (hi - lo) * BINS - 1e-9) - 1)] += 1
        data.append((values, [c / len(values) for c in counts]))
    peak = max(max(shares) for _, shares in data)
    base, o = TOP + HEIGHT, []
    for i, ((_, _, (lo, hi), name, rated, fmt, color), (values, shares)) in enumerate(zip(PANELS, data)):
        x0 = 12 + i * STEP
        o += [t(x0, 18, name, 14, INK, weight=700), t(x0, 35, f"{len(values):,} games", 12.5, INK), t(x0, 51, rated, 12, MUTED)]
        o += [rect(x0 + b * W / BINS + .5, base - s / peak * HEIGHT, W / BINS - 1, s / peak * HEIGHT, color, 1) for b, s in enumerate(shares) if s]
        median = statistics.median(values)
        mx = x0 + (median - lo) / (hi - lo) * W
        o += [line(x0, base, x0 + W, base, SPINE, 1.2), line(mx, TOP - 4, mx, base, INK, 1.4),
              t(mx, TOP - 10, f"median {fmt.format(median)}", 12, INK, "middle"),
              t(x0, base + 17, fmt.format(lo).replace(".0", ""), 11.5, MUTED), t(x0 + W, base + 17, fmt.format(hi).replace(".0", ""), 11.5, MUTED, "end")]
    save("datasets", 760, base + 26, o)


if __name__ == "__main__":
    main(pathlib.Path(sys.argv[1]).expanduser())
