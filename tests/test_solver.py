"""
Tests for solver/ — the exact retrograde tablebase and the agent evaluator.
The table is built on first use (~15 s) and cached in assets/tablebase.npz.
"""
import random
import unittest

import numpy as np

from game.board import Board
from solver import tablebase as T
from solver.evaluate import PerfectAgent, board_from_index, play_vs_perfect


def make_board(grid):
    return Board(np.array(grid, dtype=np.int8))


class TestSolver(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.tb = T.Tablebase(verbose=False)

    def test_position_count(self):
        self.assertEqual(T.N_POSITIONS, 3_542_000)
        self.assertEqual(len(self.tb.wdl), T.N_POSITIONS)

    def test_opening_is_a_draw_for_either_side(self):
        self.assertEqual(self.tb.probe(Board(), 1), (0, 0))
        self.assertEqual(self.tb.probe(Board(), 2), (0, 0))

    def test_only_two_opening_moves_hold_the_draw(self):
        outs = self.tb.move_outcomes(Board(), 1)
        drawing = sorted((p, d) for p, d, w, _ in outs if w == 0)
        self.assertEqual(drawing, [(1, "R"), (2, "L")])

    def test_win_in_one(self):
        # Pawn 3 slides up the empty column to (0,2), completing the top row.
        b = make_board([
            [1, 2, 0, 0, 0],
            [0, 0, 0, 0, 4],
            [0, 0, 0, 0, 5],
            [0, 0, 0, 0, 0],
            [0, 0, 3, 0, 6],
        ])
        self.assertEqual(self.tb.probe(b, 1), (1, 1))
        self.assertIn((3, "U"), self.tb.best_moves(b, 1))

    def test_already_lost(self):
        b = make_board([
            [4, 5, 6, 0, 0],
            [0, 0, 0, 0, 0],
            [0, 1, 0, 0, 0],
            [0, 0, 0, 2, 0],
            [3, 0, 0, 0, 0],
        ])
        self.assertEqual(self.tb.probe(b, 1), (-1, 0))

    def test_values_consistent_with_children(self):
        """Bellman check through the Board API on random reachable positions."""
        rng = random.Random(1)
        checked = 0
        while checked < 300:
            i = rng.randrange(T.N_POSITIONS)
            if T.COMBO_IS_LINE[T.POS_OPP[i]] or T.COMBO_IS_LINE[T.POS_MOVER[i]]:
                continue
            player = rng.choice((1, 2))
            b = board_from_index(i, player)
            w, d = self.tb.probe(b, player)
            outs = self.tb.move_outcomes(b, player)
            best = max(self.tb.move_score(mw, md) for _, _, mw, md in outs)
            self.assertEqual(self.tb.move_score(w, d), best)
            checked += 1

    def test_index_matches_forward_move_generation(self):
        rng = random.Random(2)
        for _ in range(200):
            i = rng.randrange(T.N_POSITIONS)
            if T.COMBO_IS_LINE[T.POS_OPP[i]] or T.COMBO_IS_LINE[T.POS_MOVER[i]]:
                continue
            b = board_from_index(i, 1)
            self.assertEqual(T.Tablebase.index_of(b, 1), i)
            via_board = sorted(T.Tablebase.index_of(b.apply_move(p, d), 2)
                               for p, d, _, _ in b.get_legal_moves(1))
            via_solver = sorted(int(x) for x in T._forward_moves(np.array([i]))[0] if x >= 0)
            self.assertEqual(via_board, via_solver)

    def test_action_targets(self):
        t = self.tb.action_targets(Board(), 1)
        self.assertEqual(t.shape, (24,))
        legal = Board().legal_action_mask(1)
        np.testing.assert_array_equal(~np.isnan(t), legal)
        self.assertEqual(int((t == 0).sum()), 2)        # two drawing moves

    def test_perfect_never_loses_to_perfect(self):
        res = play_vs_perfect(PerfectAgent(self.tb, random.Random(3)), self.tb, games=4)
        self.assertEqual(res["agent_losses"], 0)
        self.assertEqual(res["agent_wins"], 0)


if __name__ == "__main__":
    unittest.main()
