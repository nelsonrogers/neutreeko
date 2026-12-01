"""
Find the strongest checkpoint by scoring each one against a fixed minimax
ladder on the same set of randomised openings.

Usage:
    python -m training.find_peak [--dir PATH] [--depths 1,2,3,4] [--openings N]

Every checkpoint plays the same openings (each twice, colours swapped)
against every minimax depth. Its rating is the mean score over the ladder,
where score = (wins + draws/2) / games. Because the yardstick is fixed,
ratings are comparable across checkpoints and across training runs, which
neighbour-vs-neighbour matches are not.
"""
import argparse
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from training.arena import match, random_openings, default_workers
from training.evaluate import parse_depths


def episode_number(path):
    m = re.search(r"(\d+)", os.path.basename(path))
    return int(m.group(1)) if m else 0


def find_peak(ckpt_dir, depths, openings_n, plies, workers, seed):
    paths = sorted(
        [os.path.join(ckpt_dir, f) for f in os.listdir(ckpt_dir)
         if f.endswith(".pth") or f.endswith(".npz")],
        key=episode_number,
    )
    if not paths:
        print("No checkpoints found.")
        return None

    openings = random_openings(openings_n, plies, seed=seed)
    print(f"{len(paths)} checkpoints x {len(depths)} opponents, "
          f"{2 * openings_n} games each\n")
    header = f"{'Checkpoint':<28}" + "".join(f"{'d' + str(d):>8}" for d in depths) + f"{'Mean':>8}"
    print(header)
    print("─" * len(header))

    ratings = {}
    for p in paths:
        scores = []
        for d in depths:
            r = match(p, f"minimax:{d}", openings, workers=workers, seed=seed)
            scores.append(r["score"])
        ratings[p] = sum(scores) / len(scores)
        print(f"{os.path.basename(p):<28}"
              + "".join(f"{s * 100:7.1f}%" for s in scores)
              + f"{ratings[p] * 100:7.1f}%", flush=True)

    best = max(ratings, key=ratings.get)
    print(f"\nBest checkpoint: {best}  (mean score {ratings[best] * 100:.1f}%)")
    if best.endswith(".pth"):
        print(f"\nTo use it:\n  python -m training.export_weights {best} assets/weights.npz")
    return best


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dir", default="training/checkpoints")
    parser.add_argument("--depths", default="1,2,3,4")
    parser.add_argument("--openings", type=int, default=20,
                        help="random openings per opponent; each is played twice (default 20)")
    parser.add_argument("--opening-plies", type=int, default=4)
    parser.add_argument("--workers", type=int, default=default_workers())
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    find_peak(args.dir, parse_depths(args.depths), args.openings,
              args.opening_plies, args.workers, args.seed)
