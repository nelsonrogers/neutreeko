"""
Shared match-play helpers for evaluating DQN models.

Why this exists: a greedy DQN is deterministic, so two greedy nets playing
from the standard start position produce the same two games over and over.
Here every game starts from a randomised opening (a few random plies from the
start position), each opening is played twice with colours swapped, and
models are measured against a fixed ladder of minimax opponents, which gives
a stable yardstick that does not move as the network changes.
"""
import os
import random
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from ai.dqn_agent import DQNAgent
from ai.minimax import get_best_move
from game.board import Board

MAX_STEPS = 200   # moves before a game is scored as a draw


# ------------------------------------------------------------------
# Players
# ------------------------------------------------------------------

def _numpy_weights(state_dict):
    """torch state_dict of training.model.DQN -> numpy arrays for DQNAgent."""
    def arr(k):
        v = state_dict[k]
        return v.detach().cpu().numpy().astype(np.float32) if hasattr(v, "detach") \
            else np.asarray(v, dtype=np.float32)
    return {
        "W1": arr("net.0.weight"), "b1": arr("net.0.bias"),
        "W2": arr("net.2.weight"), "b2": arr("net.2.bias"),
        "W3": arr("net.4.weight"), "b3": arr("net.4.bias"),
    }


def dqn_player_from_state_dict(state_dict):
    agent = DQNAgent(weights_path="/nonexistent")
    for k, v in _numpy_weights(state_dict).items():
        setattr(agent, k, v)
    agent.loaded = True
    return agent


def load_dqn_player(path):
    """Load a greedy DQN player from a .pth checkpoint or an exported .npz."""
    if path.endswith(".npz"):
        agent = DQNAgent(weights_path=path)
        if not agent.loaded:
            raise ValueError(f"could not load weights from {path}")
        return agent
    import torch
    ckpt = torch.load(path, map_location="cpu")
    sd = ckpt["policy_state"] if isinstance(ckpt, dict) and "policy_state" in ckpt else ckpt
    return dqn_player_from_state_dict(sd)


class MinimaxPlayer:
    def __init__(self, depth):
        self.depth = depth

    def get_move(self, board, player):
        return get_best_move(board, player, self.depth)


class RandomPlayer:
    def get_move(self, board, player):
        pid, d, _, _ = random.choice(board.get_legal_moves(player))
        return pid, d


def make_player(spec):
    """
    Build a player from a string spec:
      "minimax:N"  alpha-beta minimax at depth N
      "random"     uniformly random legal moves
      anything else is treated as a path to a .pth or .npz model
    """
    if spec == "random":
        return RandomPlayer()
    if spec.startswith("minimax:"):
        return MinimaxPlayer(int(spec.split(":", 1)[1]))
    return load_dqn_player(spec)


# ------------------------------------------------------------------
# Openings and games
# ------------------------------------------------------------------

def random_openings(n, plies, seed=0):
    """
    n distinct-ish starting positions, each reached by `plies` uniformly
    random moves from the standard start. Positions where the game is
    already over, or where the side to move can win at once, are skipped
    so the opening itself does not decide the game.
    Returns a list of (grid, player_to_move).
    """
    rng = random.Random(seed)
    out = []
    while len(out) < n:
        b, p = Board(), 1
        ok = True
        for _ in range(plies):
            pid, d, _, _ = rng.choice(b.get_legal_moves(p))
            b = b.apply_move(pid, d)
            if b.check_winner():
                ok = False
                break
            p = 3 - p
        if ok and not any(b.apply_move(pid, d).check_winner()
                          for pid, d, _, _ in b.get_legal_moves(p)):
            out.append((b.grid.copy(), p))
    return out


def play_game(players, grid=None, to_move=1):
    """
    players: {1: player, 2: player}. Returns (winner, num_moves); winner 0
    means a draw (move cap reached or side to move has no legal move).
    """
    board = Board(grid) if grid is not None else Board()
    current = to_move
    for n in range(MAX_STEPS):
        move = players[current].get_move(board, current)
        if move is None:
            return 0, n
        board = board.apply_move(*move)
        winner = board.check_winner()
        if winner:
            return winner, n + 1
        current = 3 - current
    return 0, MAX_STEPS


# ------------------------------------------------------------------
# Matches (optionally in parallel)
# ------------------------------------------------------------------

def _play_pair(args):
    spec_a, spec_b, grid, to_move, seed = args
    random.seed(seed)
    a = spec_a if not isinstance(spec_a, str) else make_player(spec_a)
    b = spec_b if not isinstance(spec_b, str) else make_player(spec_b)
    res = []
    for a_side in (1, 2):
        players = {a_side: a, 3 - a_side: b}
        winner, moves = play_game(players, grid, to_move)
        res.append((0 if winner == 0 else (1 if winner == a_side else -1), moves))
    return res


def match(a, b, openings, workers=1, seed=0):
    """
    Play every opening twice (A as player 1, then A as player 2).
    a, b: player objects, or string specs (required when workers > 1 so
    each worker process can build its own copy).
    Returns dict with wins/losses/draws from A's point of view.
    """
    jobs = [(a, b, g, p, seed * 1_000_003 + i) for i, (g, p) in enumerate(openings)]
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            results = list(ex.map(_play_pair, jobs))
    else:
        results = [_play_pair(j) for j in jobs]
    flat = [r for pair in results for r in pair]
    w = sum(1 for r, _ in flat if r == 1)
    l = sum(1 for r, _ in flat if r == -1)
    d = len(flat) - w - l
    return {"wins": w, "losses": l, "draws": d, "games": len(flat),
            "score": (w + 0.5 * d) / max(1, len(flat)),
            "avg_moves": sum(m for _, m in flat) / max(1, len(flat))}


def default_workers():
    return max(1, (os.cpu_count() or 2) - 1)
