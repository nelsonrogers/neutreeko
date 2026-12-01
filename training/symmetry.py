"""
The 8 symmetries of the 5x5 Neutreeko board (rotations and reflections).

The rules and the starting position are invariant under the dihedral group
D4, so a transition (state, action, reward, next_state) seen in self-play is
equally valid after rotating or mirroring the whole board. Training on a
random symmetric copy of each sampled transition gives the network 8x more
data for free and pushes it towards symmetric Q-values.

Everything here works on the 75-float encoding produced by Board.encode
(5x5 cells x 3 channels: empty / own / opponent) and on action indices
defined by Board.action_to_move (slot * 8 + direction, where slot is the
pawn's rank in row-major order among the mover's pawns).
"""
import numpy as np

from game.constants import BOARD_SIZE, DIRECTIONS, DIR_NAMES, NUM_ACTIONS

N = BOARD_SIZE
C = N // 2  # centre index

# Each symmetry maps a centred offset (y, x) to a new centred offset.
_LINEAR = [
    lambda y, x: (y, x),     # identity
    lambda y, x: (x, -y),    # rotate 90
    lambda y, x: (-y, -x),   # rotate 180
    lambda y, x: (-x, y),    # rotate 270
    lambda y, x: (y, -x),    # mirror left/right
    lambda y, x: (-y, x),    # mirror up/down
    lambda y, x: (x, y),     # main diagonal
    lambda y, x: (-x, -y),   # anti-diagonal
]
NUM_SYMMETRIES = len(_LINEAR)

# CELL_MAP[t][i] = index of the cell that cell i lands on under symmetry t
CELL_MAP = np.zeros((NUM_SYMMETRIES, N * N), dtype=np.int64)
# DIR_MAP[t][d] = direction index that direction d becomes under symmetry t
DIR_MAP = np.zeros((NUM_SYMMETRIES, 8), dtype=np.int64)

for _t, _f in enumerate(_LINEAR):
    for _r in range(N):
        for _c in range(N):
            _y, _x = _f(_r - C, _c - C)
            CELL_MAP[_t, _r * N + _c] = (_y + C) * N + (_x + C)
    for _d, _name in enumerate(DIR_NAMES):
        _dr, _dc = DIRECTIONS[_name]
        DIR_MAP[_t, _d] = DIR_NAMES.index(
            next(n for n, v in DIRECTIONS.items() if v == _f(_dr, _dc))
        )


def transform_state(state, t):
    """Apply symmetry t to a 75-float encoded state."""
    cells = state.reshape(N * N, 3)
    out = np.empty_like(cells)
    out[CELL_MAP[t]] = cells
    return out.reshape(-1)


def _own_cells(state):
    """Sorted (row-major) cell indices of the mover's pawns."""
    return np.flatnonzero(state.reshape(N * N, 3)[:, 1])


def transform_action(state, action, t):
    """
    Map an action taken in `state` to the equivalent action in
    transform_state(state, t). The pawn slot can change because the
    row-major order of the pawns changes when the board is rotated.
    """
    own = _own_cells(state)
    slot, d = divmod(int(action), 8)
    new_cell = CELL_MAP[t][own[slot]]
    new_own = np.sort(CELL_MAP[t][own])
    new_slot = int(np.searchsorted(new_own, new_cell))
    return new_slot * 8 + int(DIR_MAP[t][d])


def transform_mask(state, mask, t):
    """Map a legal-action mask for `state` onto the transformed state."""
    out = np.zeros(NUM_ACTIONS, dtype=bool)
    for a in np.flatnonzero(mask):
        out[transform_action(state, a, t)] = True
    return out


def transform_batch(states, actions, masks, ts):
    """
    Vectorised version for a training batch.
      states:  (B, 75) float array
      actions: (B,) int array, or None
      masks:   (B, 24) bool array, or None
      ts:      (B,) symmetry index per row
    Each row must have exactly three own pawns (channel 1), which always
    holds for Board.encode output. Returns (states, actions, masks).
    """
    B = states.shape[0]
    rows = np.arange(B)
    cmap = CELL_MAP[ts]                                   # (B, 25)
    cells = states.reshape(B, N * N, 3)
    out_states = np.empty_like(cells)
    out_states[rows[:, None], cmap] = cells
    out_states = out_states.reshape(B, -1)

    # Slot permutation: where does each own pawn rank after the transform?
    own = np.nonzero(cells[:, :, 1])[1].reshape(B, 3)     # row-major order
    moved = np.take_along_axis(cmap, own, axis=1)          # (B, 3)
    new_slot = np.argsort(np.argsort(moved, axis=1), axis=1)
    dmap = DIR_MAP[ts]                                     # (B, 8)

    out_actions = None
    if actions is not None:
        slot, d = np.divmod(actions, 8)
        out_actions = new_slot[rows, slot] * 8 + dmap[rows, d]

    out_masks = None
    if masks is not None:
        m = masks.reshape(B, 3, 8)
        out = np.zeros_like(m)
        out[rows[:, None, None], new_slot[:, :, None], dmap[:, None, :]] = m
        out_masks = out.reshape(B, NUM_ACTIONS)
    return out_states, out_actions, out_masks
