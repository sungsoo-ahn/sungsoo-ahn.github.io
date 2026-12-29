"""Steam results for _posts/2026-12-26-ai-game-fun.md that the project report does not include.

Reuses the pair bootstrap and word model of bench/report_stats.py in autoresearch-autobattler
(95% intervals, resampling developers). The word model is tested on held-out developers.
Writes scripts/game_fun_stats.json, which also copies the report numbers the charts need.

Usage: uv run --no-project --with numpy --with scipy --with scikit-learn \
    python -B scripts/compute_game_fun_steam_stats.py path/to/autoresearch-autobattler
"""

import concurrent.futures as cf
import json
import pathlib
import sys

ROOT = pathlib.Path(sys.argv[1]).expanduser()
sys.path.insert(0, str(ROOT))
import numpy as np  # noqa: E402
from bench.report_stats import FAMS, ci, load, pair_boot, scores, tfidf  # noqa: E402
from sklearn.model_selection import GroupKFold  # noqa: E402

GAPS = ((10, 15), (15, 20), (20, 30), (30, 40), (40, 101))
OPUS = "claude-opus-5-6"
L, I, P = (load(f"benchmarks/steam_v2/{f}.json") for f in ("labels", "inputs", "pairs"))
IDS = sorted(L)
DEV = {k: str(L[k]["developer"] or k) for k in IDS}
RUNS = {f"{arm}:{f}": s for f in FAMS for arm in ("image", "text")
        if (s := scores("steam_v2", f"{f}-low__{arm}")) and len(s) == len(IDS)}


def fold(split):
    train, test = split
    text = np.array([I[k]["text"] for k in IDS], object)
    y = np.array([L[k]["rating"] for k in IDS], float)
    return test, tfidf(text[train], text[test], y[train])


def boot(job):
    cols, pairs = job
    point, draws = pair_boot(cols, pairs, DEV)
    out = {k: [round(point[k], 2), ci(draws[k])] for k in cols}
    diff = lambda a, b: [round(point[a] - point[b], 2), ci(draws[a] - draws[b])]
    if "words" in cols:
        out["opus - words"] = diff(f"image:{OPUS}", "words")
        out["lift"] = {k[5:]: diff(f"image:{k[5:]}", k) for k in cols if k.startswith("text:")}
    return len(pairs), out


if __name__ == "__main__":
    with cf.ProcessPoolExecutor(4) as pool:
        words = np.zeros(len(IDS))
        for test, pred in pool.map(fold, GroupKFold(10).split(IDS, None, [DEV[k] for k in IDS])):
            words[test] = pred
        image = {k: s for k, s in RUNS.items() if k.startswith("image")}
        gap = lambda p: abs(L[p[0]]["rating"] - L[p[1]]["rating"])
        jobs = [(RUNS | {"words": dict(zip(IDS, words))}, P)]
        jobs += [(image, [p for p in P if lo <= gap(p) < hi]) for lo, hi in GAPS]
        (n, overall), *gaps = pool.map(boot, jobs)
    report = load("results/report_v3_stats.json")
    series = report["series"]
    out = {
        "steam": {"n_pairs": n, "all": overall, "new": report["steam_v2"]["acc"], "n_new_pairs": report["steam_v2"]["n_new_pairs"],
                  "gap": [{"range": r, "n_pairs": m, **g} for r, (m, g) in zip(GAPS, gaps)], "genre": series["genre"]["steam_v2"]},
        "jam_gap": {b: series["gap"][b] for b in ("ld_v2", "itch_v2")},
        "looks": {b: series["looks"][b] for b in ("ld_v2", "itch_v2")},
    }
    pathlib.Path(__file__).with_name("game_fun_stats.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(overall, indent=0))
