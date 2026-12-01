"""
Evaluate a DQN model against a ladder of minimax opponents, and optionally
head-to-head against another model.

Usage:
    # Model vs minimax depths 1-4 (default)
    python -m training.evaluate assets/weights.npz

    # Choose depths, number of openings, and parallel workers
    python -m training.evaluate training/checkpoints/dqn_60000.pth \\
        --depths 1,2,3 --openings 50 --workers 4

    # Head-to-head between two models (plus the minimax ladder for each)
    python -m training.evaluate ckpt_a.pth --vs ckpt_b.pth --depths ""

Every game starts from a randomised opening (--opening-plies random moves
from the standard start), and every opening is played twice with colours
swapped, so N openings = 2N games. Greedy DQN play is deterministic, so
without random openings repeated games would just replay the same game.
Accepts .pth checkpoints and exported .npz weights.
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from training.arena import match, random_openings, default_workers


def _fmt(label, r):
    return (f"{label:<24} {r['wins']:>5} {r['losses']:>6} {r['draws']:>6}"
            f"   {r['score'] * 100:5.1f}%   {r['avg_moves']:5.1f}")


def evaluate(model, depths, openings_n, plies, workers, seed, vs=None):
    openings = random_openings(openings_n, plies, seed=seed)
    print(f"\nModel:    {model}")
    print(f"Openings: {openings_n} x 2 colours = {2 * openings_n} games per opponent "
          f"({plies} random plies, seed {seed})\n")
    print(f"{'Opponent':<24} {'Wins':>5} {'Losses':>6} {'Draws':>6}   {'Score':>6}   {'Moves':>5}")
    print("─" * 64)
    results = {}
    opponents = [f"minimax:{d}" for d in depths]
    if vs:
        opponents.append(vs)
    for opp in opponents:
        r = match(model, opp, openings, workers=workers, seed=seed)
        results[opp] = r
        label = os.path.basename(opp) if not opp.startswith("minimax") else opp
        print(_fmt(label, r), flush=True)
    print("─" * 64)
    print("Score = (wins + draws/2) / games, from the model's side.")
    return results


def parse_depths(s):
    return [int(x) for x in s.split(",") if x.strip()]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("model", help=".pth checkpoint or .npz weights")
    parser.add_argument("--vs", help="second model for a head-to-head match")
    parser.add_argument("--depths", default="1,2,3,4",
                        help="comma-separated minimax depths (default 1,2,3,4; '' for none)")
    parser.add_argument("--openings", type=int, default=50,
                        help="random openings per opponent; each is played twice (default 50)")
    parser.add_argument("--opening-plies", type=int, default=4,
                        help="random moves played to create each opening (default 4)")
    parser.add_argument("--workers", type=int, default=default_workers())
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    evaluate(args.model, parse_depths(args.depths), args.openings,
             args.opening_plies, args.workers, args.seed, vs=args.vs)
