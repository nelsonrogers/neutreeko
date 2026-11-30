"""
Judge any Neutreeko agent against the exact solver.

Usage:
    python -m solver.evaluate dqn                       # assets/weights.npz
    python -m solver.evaluate dqn:path/to/weights.npz minimax:1 minimax:4
    python -m solver.evaluate pth:training/checkpoints/dqn_60000.pth
    python -m solver.evaluate random perfect --positions 5000 --games 100

Agent specs:
    dqn[:weights.npz]   numpy DQN used by the game (ai/dqn_agent.py)
    pth:checkpoint.pth  PyTorch checkpoint (needs torch)
    minimax:DEPTH       alpha-beta search from ai/minimax.py
    random              uniform random legal move
    perfect             the solver itself (sanity check: 100% / 0 losses)

Two measurements per agent:

1. Move quality on positions reachable from the opening, sampled separately
   among won, drawn and lost positions (for the side to move).  The agent
   picks one move per position and the solver checks whether it
     * kept the result  - a win stays a win, a draw stays a draw
                          (anything else is a blunder), and
     * was optimal      - fastest win / any draw / slowest loss.
2. Games from the opening against a perfect opponent that picks uniformly
   among its optimal moves (so the games vary).  The opening is a draw, so a
   perfect agent never loses; every loss is a mistake the solver punished.
"""
import argparse
import random
import time

import numpy as np

from game.board import Board
from game.constants import P1_PAWNS, P2_PAWNS
from solver import tablebase as T

MAX_PLIES = 200


# ----------------------------------------------------------------------------
# Agents
# ----------------------------------------------------------------------------

class PerfectAgent:
    """Plays an optimal move, chosen at random among equally good ones."""

    def __init__(self, tb, rng=None):
        self.tb = tb
        self.rng = rng or random.Random()

    def get_move(self, board, player):
        moves = self.tb.best_moves(board, player)
        return self.rng.choice(moves) if moves else None


class RandomAgent:
    def __init__(self, rng=None):
        self.rng = rng or random.Random()

    def get_move(self, board, player):
        p, d, _, _ = self.rng.choice(board.get_legal_moves(player))
        return p, d


class MinimaxAgent:
    def __init__(self, depth):
        self.depth = depth

    def get_move(self, board, player):
        from ai.minimax import get_best_move
        return get_best_move(board, player, self.depth)


def make_agent(spec, tb):
    kind, _, arg = spec.partition(":")
    if kind == "dqn":
        from ai.dqn_agent import DQNAgent
        agent = DQNAgent(arg or None)
        if not agent.loaded:
            raise SystemExit(f"could not load DQN weights from {arg or 'assets/weights.npz'}")
        return agent
    if kind == "pth":
        from training.evaluate import EvalAgent
        return EvalAgent(arg)
    if kind == "minimax":
        return MinimaxAgent(int(arg or 4))
    if kind == "random":
        return RandomAgent()
    if kind == "perfect":
        return PerfectAgent(tb)
    raise SystemExit(f"unknown agent spec: {spec}")


# ----------------------------------------------------------------------------
# Reachable positions
# ----------------------------------------------------------------------------

def reachable_positions(start=None):
    """
    Indices of all non-terminal positions reachable from `start` (default:
    the opening, either side to move).  Positions are colour-blind, so this
    covers both colours.
    """
    start = start or Board()
    seeds = {T.Tablebase.index_of(start, 1), T.Tablebase.index_of(start, 2)}
    terminal = T.COMBO_IS_LINE[T.POS_OPP] | T.COMBO_IS_LINE[T.POS_MOVER]
    seen = np.zeros(T.N_POSITIONS, dtype=bool)
    frontier = np.array(sorted(seeds), dtype=np.int64)
    seen[frontier] = True
    while len(frontier):
        frontier = frontier[~terminal[frontier]]
        kids = T._forward_moves(frontier).ravel()
        kids = np.unique(kids[kids >= 0])
        kids = kids[~seen[kids]]
        seen[kids] = True
        frontier = kids
    return np.nonzero(seen & ~terminal)[0]


def board_from_index(i, player=1):
    """Board with `player` to move at position index i (pawn ids by cell order)."""
    own = P1_PAWNS if player == 1 else P2_PAWNS
    opp = P2_PAWNS if player == 1 else P1_PAWNS
    g = np.zeros(T.CELLS, dtype=np.int8)
    g[T.COMBO_CELLS[T.POS_MOVER[i]]] = own
    g[T.COMBO_CELLS[T.POS_OPP[i]]] = opp
    return Board(g.reshape(T.N, T.N))


# ----------------------------------------------------------------------------
# Measurements
# ----------------------------------------------------------------------------

def move_quality(agent, tb, positions, seed=0):
    """
    Grade one agent move per position.  `positions` maps a category name
    ("win", "draw", "loss": the exact value for the side to move) to an array
    of position indices.  Returns {category: {"n", "optimal", "kept"}}.
    """
    rng = random.Random(seed)
    out = {}
    for cat, idx in positions.items():
        c = {"n": 0, "optimal": 0, "kept": 0}
        for i in idx:
            player = rng.choice((1, 2))   # exercise both colours / pawn ids
            board = board_from_index(int(i), player)
            outs = tb.move_outcomes(board, player)
            scores = {(p, d): tb.move_score(w, dd) for p, d, w, dd in outs}
            wdl_of = {(p, d): w for p, d, w, _ in outs}
            value = max(wdl_of.values())
            move = tuple(agent.get_move(board, player))
            c["n"] += 1
            c["optimal"] += scores[move] == max(scores.values())
            c["kept"] += wdl_of[move] == value
        out[cat] = c
    return out


def play_vs_perfect(agent, tb, games, seed=0):
    """Agent vs randomised perfect player from the opening, alternating colours."""
    rng = random.Random(seed)
    perfect = PerfectAgent(tb, rng)
    res = {"games": games, "agent_wins": 0, "draws": 0, "agent_losses": 0,
           "plies_to_loss": []}
    for g in range(games):
        agent_player = 1 if g % 2 == 0 else 2
        board, current = Board(), 1 + (g // 2) % 2   # vary who moves first too
        for ply in range(MAX_PLIES):
            mover = agent if current == agent_player else perfect
            p, d = mover.get_move(board, current)
            board = board.apply_move(p, d)
            w = board.check_winner()
            if w:
                if w == agent_player:
                    res["agent_wins"] += 1
                else:
                    res["agent_losses"] += 1
                    res["plies_to_loss"].append(ply + 1)
                break
            current = 3 - current
        else:
            res["draws"] += 1
    return res


def _pct(a, b):
    return f"{100 * a / b:5.1f}%" if b else "   n/a"


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("agents", nargs="+", help="agent specs (see above)")
    ap.add_argument("--positions", type=int, default=500,
                    help="positions graded per category (win / draw / loss)")
    ap.add_argument("--games", type=int, default=40,
                    help="games vs the perfect player (even number)")
    ap.add_argument("--table", default=T.DEFAULT_PATH)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    t0 = time.perf_counter()
    tb = T.Tablebase(args.table)
    reach = reachable_positions()
    rng = np.random.default_rng(args.seed)
    sample = {}
    for cat, v in (("win", 1), ("draw", 0), ("loss", -1)):
        pool = reach[tb.wdl[reach] == v]
        sample[cat] = rng.choice(pool, size=min(args.positions, len(pool)), replace=False)
    print(f"table ready in {time.perf_counter() - t0:.1f}s: {len(reach):,} positions "
          f"reachable from the opening; grading {args.positions} winning, "
          f"drawn and lost positions per agent\n")

    for spec in args.agents:
        agent = make_agent(spec, tb)
        t = time.perf_counter()
        q = move_quality(agent, tb, sample, seed=args.seed)
        g = play_vs_perfect(agent, tb, args.games, seed=args.seed)
        losses = g["plies_to_loss"]
        print(f"== {spec}")
        print(f"  in winning positions: kept the win {_pct(q['win']['kept'], q['win']['n'])}, "
              f"fastest win {_pct(q['win']['optimal'], q['win']['n'])}")
        print(f"  in drawn positions:   kept the draw {_pct(q['draw']['kept'], q['draw']['n'])}")
        print(f"  in lost positions:    slowest loss {_pct(q['loss']['optimal'], q['loss']['n'])}")
        print(f"  vs perfect, {g['games']} games: "
              f"{g['agent_wins']} W / {g['draws']} D / {g['agent_losses']} L"
              + (f"   (median loss at ply {int(np.median(losses))})" if losses else ""))
        print(f"  ({time.perf_counter() - t:.1f}s)\n")


if __name__ == "__main__":
    main()
