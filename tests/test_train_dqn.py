"""
Tests for the negamax learning target in training/train_dqn.py.
Skipped when torch is not installed (it is only needed for training).
"""
import unittest

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None


class _Fixed(torch.nn.Module if torch else object):
    """Fake network returning the same Q-vector for every state."""
    def __init__(self, q):
        super().__init__()
        self.q = torch.tensor(q, dtype=torch.float32)

    def forward(self, x):
        return self.q.expand(x.shape[0], -1)


@unittest.skipIf(torch is None, "torch not installed")
class TestNegamaxTarget(unittest.TestCase):

    def setUp(self):
        from training.train_dqn import negamax_targets
        self.f = negamax_targets
        q = [0.0] * 24
        q[0], q[1], q[2] = 0.9, 0.5, -0.3   # action 0 is best but may be illegal
        self.net = _Fixed(q)

    def _run(self, reward, legal, done):
        mask = torch.zeros(1, 24, dtype=torch.bool)
        mask[0, legal] = True
        return self.f(self.net, self.net, torch.tensor([reward]),
                      torch.zeros(1, 75), mask, torch.tensor([float(done)]),
                      gamma=0.9).item()

    def test_terminal_win_is_reward(self):
        self.assertAlmostEqual(self._run(1.0, [], True), 1.0)

    def test_bootstrap_is_negated_opponent_value(self):
        # Opponent's best legal reply is worth 0.9 to them -> -0.81 to us
        self.assertAlmostEqual(self._run(0.0, [0, 1, 2], False), -0.81, places=5)

    def test_illegal_actions_are_ignored(self):
        # Action 0 illegal: opponent's best is action 1 (0.5)
        self.assertAlmostEqual(self._run(0.0, [1, 2], False), -0.45, places=5)

    def test_no_legal_reply_does_not_bootstrap(self):
        self.assertAlmostEqual(self._run(0.0, [], False), 0.0)


if __name__ == "__main__":
    unittest.main()
