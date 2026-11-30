"""
Exact retrograde solver (endgame tablebase) for Neutreeko.

Every legal position is described from the point of view of the side to move:
``(mover, opponent)``, two disjoint sets of 3 cells on the 5x5 board.  Pawn
identities and colours do not matter, so the whole game has

    C(25, 3) * C(22, 3) = 2300 * 1540 = 3,542,000 positions.

For each one the solver stores

* ``wdl``  : +1 win / 0 draw / -1 loss for the side to move (game-theoretic),
* ``dist`` : number of plies until the game ends under optimal play (the winner
  plays the fastest win, the loser the slowest loss).  0 for draws.

The algorithm is classic retrograde analysis, vectorised with numpy:

1. Positions where the opponent already has 3 in a row are losses in 0.
2. Every other position starts with a counter = its number of legal moves.
3. Process the positions resolved at distance n, level by level:
   * a LOSS child makes every unresolved parent a WIN at n + 1;
   * a WIN child decrements its parents' counters; a parent whose counter
     reaches 0 has only losing moves, so it is a LOSS at n + 1.
4. Whatever is left unresolved is a draw (both sides can avoid losing forever;
   with the official repetition rule the game is drawn).

Parents are generated with "un-moves": a pawn that ended a slide on cell x in
direction d must be stopped at x (the next cell along d is off-board or
occupied), and it came from any empty cell behind it along -d.
"""
import os
import time
from itertools import combinations
from math import comb

import numpy as np

N = 5
CELLS = N * N
DIRS = [(0, 1), (0, -1), (-1, 0), (1, 0), (-1, 1), (-1, -1), (1, 1), (1, -1)]
NUM_DIRS = len(DIRS)

N_COMBOS = comb(CELLS, 3)          # 2300 three-cell sets
N_OPP = comb(CELLS - 3, 3)         # 1540 ways to place the opponent
N_POSITIONS = N_COMBOS * N_OPP     # 3,542,000

DEFAULT_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "assets", "tablebase.npz",
)

# ----------------------------------------------------------------------------
# Static tables
# ----------------------------------------------------------------------------

# STEP[cell, d] = neighbour of `cell` in direction d, or -1 if off-board.
STEP = np.full((CELLS, NUM_DIRS), -1, dtype=np.int64)
for _c in range(CELLS):
    _r, _q = divmod(_c, N)
    for _d, (_dr, _dc) in enumerate(DIRS):
        _nr, _nq = _r + _dr, _q + _dc
        if 0 <= _nr < N and 0 <= _nq < N:
            STEP[_c, _d] = _nr * N + _nq
OPPOSITE = np.array([1, 0, 3, 2, 7, 6, 5, 4])   # index of -d for each d

# All 3-cell sets, as sorted cell triples and bitmasks, ordered by mask so
# that np.searchsorted gives the rank of a mask.
_triples = np.array(list(combinations(range(CELLS), 3)), dtype=np.int64)
_masks = (1 << _triples).sum(axis=1)
_order = np.argsort(_masks)
COMBO_CELLS = _triples[_order]               # (2300, 3)
COMBO_MASK = _masks[_order]                  # (2300,) ascending


def _is_line(cells):
    a, b, c = sorted(cells)
    ra, ca = divmod(a, N)
    rb, cb = divmod(b, N)
    rc, cc = divmod(c, N)
    dr, dc = rb - ra, cb - ca
    if max(abs(dr), abs(dc)) != 1:
        return False
    return rc - rb == dr and cc - cb == dc


COMBO_IS_LINE = np.array([_is_line(t) for t in COMBO_CELLS], dtype=bool)


def rank_masks(masks):
    """Bitmask(s) of 3 cells -> combo index in [0, 2300)."""
    return np.searchsorted(COMBO_MASK, masks)


# Compact position index: PAIR_INDEX[m * 2300 + o] for disjoint combos m, o.
_disjoint = (COMBO_MASK[:, None] & COMBO_MASK[None, :]) == 0
PAIR_INDEX = np.full(N_COMBOS * N_COMBOS, -1, dtype=np.int32)
PAIR_INDEX[_disjoint.ravel()] = np.arange(N_POSITIONS, dtype=np.int32)
POS_MOVER, POS_OPP = (a.astype(np.int32) for a in np.nonzero(_disjoint))
del _disjoint
assert len(POS_MOVER) == N_POSITIONS


def position_index(mover_combo, opp_combo):
    return PAIR_INDEX[np.asarray(mover_combo, dtype=np.int64) * N_COMBOS + opp_combo]


# ----------------------------------------------------------------------------
# Move / un-move generation (vectorised over many positions)
# ----------------------------------------------------------------------------

def _bit(cells):
    return np.left_shift(np.int64(1), cells)


def _forward_moves(idx):
    """
    For positions `idx`, return an int32 array (len(idx), 24) with the index
    of the successor position after mover pawn k slides in direction d
    (column k * 8 + d), or -1 if that move is illegal.  Pawns are taken in
    increasing cell order.
    """
    m = POS_MOVER[idx]
    o = POS_OPP[idx]
    m_mask = COMBO_MASK[m]
    o_mask = COMBO_MASK[o]
    occ = m_mask | o_mask
    out = np.full((len(idx), 3 * NUM_DIRS), -1, dtype=np.int32)
    for k in range(3):
        src = COMBO_CELLS[m, k]
        for d in range(NUM_DIRS):
            cur = src.copy()
            for _ in range(N - 1):
                nxt = STEP[cur, d]
                ok = nxt >= 0
                ok[ok] &= (occ[ok] >> nxt[ok]) & 1 == 0
                if not ok.any():
                    break
                cur = np.where(ok, nxt, cur)
            moved = cur != src
            if not moved.any():
                continue
            new_mask = m_mask[moved] ^ _bit(src[moved]) ^ _bit(cur[moved])
            # Successor is seen from the opponent's side: (o, new mover set).
            child = position_index(o[moved], rank_masks(new_mask))
            out[moved, k * NUM_DIRS + d] = child
    return out


def _unmoves(idx):
    """
    For child positions `idx`, return the indices of all parent positions
    (one entry per parent->child move edge).  In the child, the side that
    just moved is the *opponent*; in the parent it was the side to move.
    """
    m = POS_MOVER[idx]
    o = POS_OPP[idx]
    m_mask = COMBO_MASK[m]
    o_mask = COMBO_MASK[o]
    occ = m_mask | o_mask
    parents = []
    for k in range(3):
        dst = COMBO_CELLS[o, k]
        for d in range(NUM_DIRS):
            # The slide must have stopped at dst: next cell off-board or occupied.
            ahead = STEP[dst, d]
            stopped = ahead < 0
            on = ~stopped
            stopped[on] = (occ[on] >> ahead[on]) & 1 == 1
            back = OPPOSITE[d]
            cur = np.where(stopped, dst, -1)
            for _ in range(N - 1):
                live = cur >= 0
                nxt = np.full_like(cur, -1)
                nxt[live] = STEP[cur[live], back]
                live = nxt >= 0
                live[live] = (occ[live] >> nxt[live]) & 1 == 0
                if not live.any():
                    break
                cur = np.where(live, nxt, -1)
                sel = np.nonzero(live)[0]
                old_mask = o_mask[sel] ^ _bit(dst[sel]) ^ _bit(cur[sel])
                parents.append(position_index(rank_masks(old_mask), m[sel]))
    if not parents:
        return np.empty(0, dtype=np.int32)
    return np.concatenate(parents)


# ----------------------------------------------------------------------------
# Solve
# ----------------------------------------------------------------------------

def solve(chunk=250_000, verbose=True):
    """Run the retrograde analysis. Returns (wdl int8, dist uint8, stats)."""
    t0 = time.perf_counter()
    log = print if verbose else (lambda *a, **k: None)

    wdl = np.zeros(N_POSITIONS, dtype=np.int8)
    dist = np.zeros(N_POSITIONS, dtype=np.uint8)
    resolved = np.zeros(N_POSITIONS, dtype=bool)

    opp_line = COMBO_IS_LINE[POS_OPP]
    mover_line = COMBO_IS_LINE[POS_MOVER]
    # Opponent completed a line on their last move: side to move has lost.
    wdl[opp_line] = -1
    resolved[opp_line] = True
    # Mover already in line but opponent not: cannot arise in a real game
    # (the game would have ended). Mark as a win in 0 so it is never a parent.
    unreachable = mover_line & ~opp_line
    wdl[unreachable] = 1
    resolved[unreachable] = True

    # Counter of not-yet-refuted moves for every open position.
    counter = np.zeros(N_POSITIONS, dtype=np.int16)
    open_idx = np.nonzero(~resolved)[0]
    for s in range(0, len(open_idx), chunk):
        part = open_idx[s:s + chunk]
        counter[part] = (_forward_moves(part) >= 0).sum(axis=1)
    no_moves = (~resolved) & (counter == 0)
    log(f"[solver] move counts done in {time.perf_counter() - t0:.1f}s; "
        f"positions with no legal move: {int(no_moves.sum())}")

    frontier_loss = np.nonzero(opp_line)[0]
    frontier_win = np.empty(0, dtype=np.int64)
    n = 0
    while len(frontier_loss) or len(frontier_win):
        new_win = []
        for s in range(0, len(frontier_loss), chunk):
            par = _unmoves(frontier_loss[s:s + chunk])
            par = np.unique(par[~resolved[par]])
            resolved[par] = True
            wdl[par] = 1
            dist[par] = n + 1
            new_win.append(par)
        new_loss = []
        for s in range(0, len(frontier_win), chunk):
            par = _unmoves(frontier_win[s:s + chunk])
            par = par[~resolved[par]]
            if len(par) == 0:
                continue
            uniq, cnt = np.unique(par, return_counts=True)
            counter[uniq] -= cnt.astype(np.int16)
            done = uniq[counter[uniq] == 0]
            resolved[done] = True
            wdl[done] = -1
            dist[done] = n + 1
            new_loss.append(done)
        frontier_win = np.concatenate(new_win) if new_win else np.empty(0, np.int64)
        frontier_loss = np.concatenate(new_loss) if new_loss else np.empty(0, np.int64)
        n += 1
        if verbose and (len(frontier_win) or len(frontier_loss)):
            log(f"[solver] ply {n:3d}: +{len(frontier_win):8d} wins "
                f"+{len(frontier_loss):8d} losses  ({time.perf_counter() - t0:.1f}s)")

    elapsed = time.perf_counter() - t0
    real = ~unreachable
    stats = {
        "positions": int(real.sum()),
        "wins": int(((wdl == 1) & real).sum()),
        "losses": int((wdl == -1).sum()),
        "draws": int((wdl == 0).sum()),
        "max_dist": int(dist[real].max()),
        "no_move_positions": int(no_moves.sum()),
        "seconds": round(elapsed, 1),
    }
    log(f"[solver] done in {elapsed:.1f}s: {stats}")
    return wdl, dist, stats


# ----------------------------------------------------------------------------
# Table I/O and lookup
# ----------------------------------------------------------------------------

def save(path, wdl, dist):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    np.savez_compressed(path, wdl=wdl, dist=dist)


class Tablebase:
    """Lookup interface over a solved table. Works with game.board.Board."""

    def __init__(self, path=DEFAULT_PATH, build_if_missing=True, verbose=True):
        if os.path.exists(path):
            data = np.load(path)
            self.wdl, self.dist = data["wdl"], data["dist"]
        elif build_if_missing:
            self.wdl, self.dist, _ = solve(verbose=verbose)
            save(path, self.wdl, self.dist)
        else:
            raise FileNotFoundError(path)

    # -- encoding -----------------------------------------------------------

    @staticmethod
    def index_of(board, player):
        """Position index of `board` with `player` (1 or 2) to move."""
        grid = np.asarray(board.grid).ravel()
        own = (1, 2, 3) if player == 1 else (4, 5, 6)
        is_own = np.isin(grid, own)
        is_opp = (grid != 0) & ~is_own
        m_mask = int((1 << np.nonzero(is_own)[0]).sum())
        o_mask = int((1 << np.nonzero(is_opp)[0]).sum())
        return int(position_index(rank_masks(m_mask), rank_masks(o_mask)))

    # -- queries --------------------------------------------------------------

    def probe(self, board, player):
        """(wdl, dist) for `player` to move: wdl in {+1, 0, -1}."""
        i = self.index_of(board, player)
        return int(self.wdl[i]), int(self.dist[i])

    def move_outcomes(self, board, player):
        """
        Exact value of every legal move for `player`, from `player`'s point
        of view.  Returns a list of (pawn_id, direction, wdl, dist) where
        dist is the number of plies until the game ends after this move
        (counting the move itself), or 0 for a draw.
        """
        out = []
        for pawn_id, direction, _, _ in board.get_legal_moves(player):
            child = board.apply_move(pawn_id, direction)
            if child.check_winner() == player:
                out.append((pawn_id, direction, 1, 1))
                continue
            w, d = self.probe(child, 3 - player)
            out.append((pawn_id, direction, -w, d + 1 if w else 0))
        return out

    @staticmethod
    def move_score(wdl, dist):
        """Sort key: win fastest > draw > lose slowest."""
        if wdl > 0:
            return 1000 - dist
        if wdl < 0:
            return -1000 + dist
        return 0

    def best_moves(self, board, player):
        """All optimal (pawn_id, direction) moves."""
        outs = self.move_outcomes(board, player)
        if not outs:
            return []
        scores = [self.move_score(w, d) for _, _, w, d in outs]
        best = max(scores)
        return [(p, dr) for (p, dr, _, _), s in zip(outs, scores) if s == best]

    def action_targets(self, board, player):
        """
        Teacher signal for a 24-action network: float array (24,) with +1 for
        winning moves, 0 for drawing moves, -1 for losing moves and NaN for
        illegal actions.  Wins/losses are shaded by distance so faster wins
        and slower losses score higher (|value| in (0.5, 1]).
        """
        from game.constants import P1_PAWNS, P2_PAWNS, DIR_NAMES
        pawns = list(P1_PAWNS) if player == 1 else list(P2_PAWNS)
        t = np.full(3 * NUM_DIRS, np.nan, dtype=np.float32)
        for pawn_id, direction, w, d in self.move_outcomes(board, player):
            a = pawns.index(pawn_id) * NUM_DIRS + DIR_NAMES.index(direction)
            t[a] = 0.0 if w == 0 else w * (1.0 - 0.5 * min(d, 255) / 256)
        return t


def main():
    import argparse
    import resource
    ap = argparse.ArgumentParser(description="Solve Neutreeko exactly.")
    ap.add_argument("--out", default=DEFAULT_PATH)
    args = ap.parse_args()
    wdl, dist, stats = solve()
    save(args.out, wdl, dist)
    peak_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    print(f"[solver] saved {args.out} ({os.path.getsize(args.out) / 1e6:.1f} MB); "
          f"peak RSS {peak_mb:.0f} MB")


if __name__ == "__main__":
    main()
