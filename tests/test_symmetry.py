"""
Tests for training/symmetry.py: the 8 board symmetries must commute with
encoding, legal-move generation and move application.
"""
import random
import unittest

import numpy as np

from game.board import Board
from training.symmetry import (
    CELL_MAP, NUM_SYMMETRIES, transform_state, transform_action, transform_mask,
    transform_batch,
)


def transform_board(board, t):
    flat = board.grid.reshape(-1)
    out = np.zeros_like(flat)
    out[CELL_MAP[t]] = flat
    return Board(out.reshape(5, 5))


def random_boards(n, seed=0):
    rng = random.Random(seed)
    boards = []
    for _ in range(n):
        b, player = Board(), 1
        for _ in range(rng.randint(0, 20)):
            moves = b.get_legal_moves(player)
            pid, d, _, _ = rng.choice(moves)
            nb = b.apply_move(pid, d)
            if nb.check_winner():
                break
            b, player = nb, 3 - player
        boards.append((b, player))
    return boards


class TestSymmetry(unittest.TestCase):

    def test_cell_maps_are_permutations(self):
        for t in range(NUM_SYMMETRIES):
            self.assertEqual(sorted(CELL_MAP[t]), list(range(25)))

    def test_symmetries_are_distinct(self):
        self.assertEqual(len({tuple(m) for m in CELL_MAP}), NUM_SYMMETRIES)

    def test_start_position_is_symmetric_under_left_right_mirror(self):
        b = Board()
        np.testing.assert_array_equal(
            transform_state(b.encode(1), 4), b.encode(1))

    def test_state_transform_matches_board_transform(self):
        for b, p in random_boards(30):
            for t in range(NUM_SYMMETRIES):
                np.testing.assert_array_equal(
                    transform_state(b.encode(p), t),
                    transform_board(b, t).encode(p))

    def test_mask_transform_matches_board_transform(self):
        for b, p in random_boards(30, seed=1):
            for t in range(NUM_SYMMETRIES):
                np.testing.assert_array_equal(
                    transform_mask(b.encode(p), b.legal_action_mask(p), t),
                    transform_board(b, t).legal_action_mask(p))

    def test_action_transform_commutes_with_moves(self):
        for b, p in random_boards(30, seed=2):
            s = b.encode(p)
            for a in np.flatnonzero(b.legal_action_mask(p)):
                after = b.apply_move(*b.action_to_move(a, p))
                for t in range(NUM_SYMMETRIES):
                    tb = transform_board(b, t)
                    ta = transform_action(s, a, t)
                    t_after = tb.apply_move(*tb.action_to_move(ta, p))
                    np.testing.assert_array_equal(
                        t_after.grid != 0, transform_board(after, t).grid != 0)
                    np.testing.assert_array_equal(
                        t_after.encode(p), transform_board(after, t).encode(p))

    def test_batch_transform_matches_single_transforms(self):
        rng = np.random.default_rng(0)
        data = random_boards(40, seed=3)
        states = np.stack([b.encode(p) for b, p in data])
        masks = np.stack([b.legal_action_mask(p) for b, p in data])
        actions = np.array([rng.choice(np.flatnonzero(m)) for m in masks])
        ts = rng.integers(0, NUM_SYMMETRIES, size=len(data))
        bs, ba, bm = transform_batch(states, actions, masks, ts)
        for i in range(len(data)):
            np.testing.assert_array_equal(bs[i], transform_state(states[i], ts[i]))
            self.assertEqual(ba[i], transform_action(states[i], actions[i], ts[i]))
            np.testing.assert_array_equal(bm[i], transform_mask(states[i], masks[i], ts[i]))


if __name__ == "__main__":
    unittest.main()
