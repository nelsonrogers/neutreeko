"""
Self-play DQN training for Neutreeko.

Usage:
    # Start fresh
    python -m training.train_dqn

    # Resume from a checkpoint (adds more episodes on top)
    python -m training.train_dqn --resume training/checkpoints/dqn_20000.pth

    # Resume and specify how many additional episodes to run
    python -m training.train_dqn --resume training/checkpoints/dqn_20000.pth --episodes 20000

Produces:  training/checkpoints/dqn_<episode>.pth
           assets/weights.npz  (auto-exported at the end)

Checkpoint format
-----------------
Each .pth file is a dict with keys:
    policy_state   – policy network weights
    target_state   – target network weights
    optimizer_state – Adam optimizer state (preserves momentum)
    total_steps    – global step counter (keeps ε schedule correct)
    episode        – episode number at time of save

Learning target (negamax)
-------------------------
Both players share one network, and Q(s, a) is always read from the point of
view of the player to move in s. After the mover plays a, the next state s'
belongs to the *opponent*, so the value of s' for the mover is minus the
opponent's best value there:

    y = r                                    if the move ends the game
    y = r - gamma * Q_target(s', a*)         otherwise
        a* = argmax over the opponent's *legal* actions of Q_policy(s', .)

s' is encoded from the opponent's perspective and a* is chosen under the
opponent's legal-move mask (Double DQN). Each sampled transition is passed
through a random one of the board's 8 symmetries (see training/symmetry.py).
"""
import argparse
import sys
import os
import random
import math

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

# Allow running from repo root
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from game.board import Board
from game.constants import NUM_ACTIONS
from training.model import DQN
from training.export_weights import export_weights
from training.symmetry import NUM_SYMMETRIES, transform_batch
from training.arena import dqn_player_from_state_dict, random_openings, match, MinimaxPlayer

# ------------------------------------------------------------------
# Hyper-parameters
# ------------------------------------------------------------------
EPISODES         = 20_000
BATCH_SIZE       = 128
GAMMA            = 0.99
LR               = 5e-4
REPLAY_CAPACITY  = 200_000
EPS_START        = 1.0
EPS_END          = 0.05
EPS_DECAY        = 100_000       # steps (e-folding) to decay epsilon
TARGET_SYNC      = 2_000         # steps between target network updates
TRAIN_EVERY      = 2             # environment steps per gradient step
CHECKPOINT_EVERY = 5_000         # episodes
MAX_STEPS        = 200           # max moves per game (prevent infinite loops)
AUGMENT          = True          # random board symmetry per sampled transition

# Evaluation during training (vs minimax, randomised openings)
EVAL_DEPTHS      = (1, 2)
EVAL_OPENINGS    = 10            # each played twice, colours swapped

# Reward shaping (off by default).
# The old shaping included a -10 "opponent threatens to win" term, which at
# 0.06 scale cost 0.6 per step, comparable to the +1 win reward, so the net
# learned to chase the heuristic rather than to win. With the negamax target
# the terminal reward propagates properly on its own. If you turn shaping
# back on, keep it well below 1/MAX_STEPS-ish per step, e.g. 0.005.
SHAPE_SCALE      = 0.0

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CKPT_DIR = os.path.join(os.path.dirname(__file__), "checkpoints")
os.makedirs(CKPT_DIR, exist_ok=True)


# ------------------------------------------------------------------
# Replay buffer
# ------------------------------------------------------------------
class ReplayBuffer:
    """
    Fixed-size ring buffer of (state, action, reward, next_state,
    next_mask, done). next_state is encoded from the perspective of the
    player who moves next (the opponent), and next_mask is that player's
    legal-action mask.
    """

    def __init__(self, capacity):
        self.capacity = capacity
        self.states      = np.zeros((capacity, 75), dtype=np.float32)
        self.actions     = np.zeros(capacity, dtype=np.int64)
        self.rewards     = np.zeros(capacity, dtype=np.float32)
        self.next_states = np.zeros((capacity, 75), dtype=np.float32)
        self.next_masks  = np.zeros((capacity, NUM_ACTIONS), dtype=bool)
        self.dones       = np.zeros(capacity, dtype=np.float32)
        self.pos = 0
        self.size = 0

    def push(self, state, action, reward, next_state, next_mask, done):
        i = self.pos
        self.states[i] = state
        self.actions[i] = action
        self.rewards[i] = reward
        self.next_states[i] = next_state
        self.next_masks[i] = next_mask
        self.dones[i] = done
        self.pos = (self.pos + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, n, augment=True):
        idx = np.random.randint(0, self.size, size=n)
        s, a = self.states[idx], self.actions[idx]
        ns, nm = self.next_states[idx], self.next_masks[idx]
        if augment:
            # Same symmetry for s and s' so the transition stays consistent.
            ts = np.random.randint(0, NUM_SYMMETRIES, size=n)
            s, a, _ = transform_batch(s, a, None, ts)
            ns, _, nm = transform_batch(ns, None, nm, ts)
        t = lambda x, dt: torch.as_tensor(x, dtype=dt, device=DEVICE)
        return (t(s, torch.float32), t(a, torch.long),
                t(self.rewards[idx], torch.float32), t(ns, torch.float32),
                t(nm, torch.bool), t(self.dones[idx], torch.float32))

    def __len__(self):
        return self.size


# ------------------------------------------------------------------
# Epsilon schedule
# ------------------------------------------------------------------
def epsilon(step):
    return EPS_END + (EPS_START - EPS_END) * math.exp(-step / EPS_DECAY)


# ------------------------------------------------------------------
# Action selection
# ------------------------------------------------------------------
def select_action(board, player, policy_net, step, greedy=False):
    """Epsilon-greedy action selection. Returns action index (0-23)."""
    mask = board.legal_action_mask(player)
    if not mask.any():
        return None

    eps = 0.0 if greedy else epsilon(step)
    if random.random() < eps:
        legal_indices = np.where(mask)[0]
        return int(random.choice(legal_indices))

    state = torch.tensor(board.encode(player), dtype=torch.float32, device=DEVICE).unsqueeze(0)
    with torch.no_grad():
        q = policy_net(state).squeeze(0).cpu().numpy()
    q[~mask] = -np.inf
    return int(np.argmax(q))


# ------------------------------------------------------------------
# Training step
# ------------------------------------------------------------------
@torch.no_grad()
def negamax_targets(policy_net, target_net, rewards, next_states, next_masks,
                    dones, gamma=GAMMA):
    """y = r - gamma * Q_target(s', argmax_legal Q_policy(s', .)) * (1 - done)."""
    # Opponent's best reply in s' (Double DQN, illegal moves masked out)
    next_policy = policy_net(next_states).masked_fill(~next_masks, -float("inf"))
    next_actions = next_policy.argmax(dim=1, keepdim=True)
    next_q = target_net(next_states).gather(1, next_actions).squeeze(1)
    # No legal reply: no bootstrap (treated as a neutral, drawn position)
    next_q = torch.where(next_masks.any(dim=1), next_q, torch.zeros_like(next_q))
    # Negamax: the opponent's value is the negative of ours
    return rewards - gamma * next_q * (1 - dones)


def optimize(policy_net, target_net, optimizer, replay, batch_size=BATCH_SIZE,
             augment=AUGMENT):
    if len(replay) < batch_size:
        return None
    states, actions, rewards, next_states, next_masks, dones = \
        replay.sample(batch_size, augment=augment)

    q_values = policy_net(states).gather(1, actions.unsqueeze(1)).squeeze(1)

    targets = negamax_targets(policy_net, target_net, rewards, next_states,
                              next_masks, dones)
    loss = nn.SmoothL1Loss()(q_values, targets)
    optimizer.zero_grad()
    loss.backward()
    nn.utils.clip_grad_norm_(policy_net.parameters(), 1.0)
    optimizer.step()
    return loss.item()


# ------------------------------------------------------------------
# Checkpoint helpers
# ------------------------------------------------------------------

def save_checkpoint(path, policy_net, target_net, optimizer, total_steps, episode):
    torch.save({
        "policy_state":    policy_net.state_dict(),
        "target_state":    target_net.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "total_steps":     total_steps,
        "episode":         episode,
    }, path)


def load_checkpoint(path, policy_net, target_net, optimizer):
    """
    Load a checkpoint. Supports both the new dict format and the old format
    (plain state_dict saved by earlier versions of this script).
    Returns (total_steps, episode_offset) so the training loop can resume.
    """
    ckpt = torch.load(path, map_location=DEVICE)

    if isinstance(ckpt, dict) and "policy_state" in ckpt:
        # New format
        policy_net.load_state_dict(ckpt["policy_state"])
        target_net.load_state_dict(ckpt["target_state"])
        optimizer.load_state_dict(ckpt["optimizer_state"])
        total_steps    = ckpt["total_steps"]
        episode_offset = ckpt["episode"]
    else:
        # Old format: plain state_dict (no optimizer / step info)
        policy_net.load_state_dict(ckpt)
        target_net.load_state_dict(ckpt)
        total_steps    = 0
        episode_offset = 0
        print("  Warning: old-format checkpoint — epsilon schedule restarts from 0.")

    return total_steps, episode_offset


# ------------------------------------------------------------------
# Reward shaping helper
# ------------------------------------------------------------------

def _pairwise_dist(positions):
    return sum(
        abs(positions[i][0] - positions[j][0]) + abs(positions[i][1] - positions[j][1])
        for i in range(3) for j in range(i + 1, 3)
    )


def _alignment(positions):
    return sum(
        1
        for i in range(3) for j in range(i + 1, 3)
        if (positions[i][0] == positions[j][0]
            or positions[i][1] == positions[j][1]
            or abs(positions[i][0] - positions[j][0])
               == abs(positions[i][1] - positions[j][1]))
    )


def board_score(board, player):
    """
    Relative heuristic score for player (higher = better), used only when
    SHAPE_SCALE > 0:
      1. Proximity: own pieces closer together is better; opponent closer is worse
      2. Alignment: own pairs sharing row/col/diagonal score higher; opponent's hurts
    The old "-10 if the opponent can win next move" term is gone: tactics
    are what the negamax target is for, and that term dwarfed the win reward.
    """
    opponent = 3 - player
    own_pos  = board.pawn_positions(player)
    opp_pos  = board.pawn_positions(opponent)
    return (
        (-_pairwise_dist(own_pos) + 3 * _alignment(own_pos))
        - (-_pairwise_dist(opp_pos) + 3 * _alignment(opp_pos))
    )


def evaluate_net(policy_net, depths=EVAL_DEPTHS, openings=EVAL_OPENINGS, seed=12345):
    """Score vs each minimax depth on fixed random openings. Returns {depth: score}."""
    player = dqn_player_from_state_dict(policy_net.state_dict())
    ops = random_openings(openings, 4, seed=seed)
    return {d: match(player, MinimaxPlayer(d), ops, seed=seed)["score"] for d in depths}


# ------------------------------------------------------------------
# Main training loop
# ------------------------------------------------------------------

def train(resume_path=None, extra_episodes=None, shape_scale=SHAPE_SCALE,
          augment=AUGMENT, eps_decay=EPS_DECAY, seed=None):
    global EPS_DECAY
    EPS_DECAY = eps_decay
    if seed is not None:
        random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)

    policy_net = DQN().to(DEVICE)
    target_net = DQN().to(DEVICE)
    target_net.load_state_dict(policy_net.state_dict())
    target_net.eval()

    optimizer = optim.Adam(policy_net.parameters(), lr=LR)
    replay = ReplayBuffer(REPLAY_CAPACITY)

    total_steps    = 0
    episode_offset = 0

    if resume_path:
        print(f"Resuming from: {resume_path}")
        total_steps, episode_offset = load_checkpoint(
            resume_path, policy_net, target_net, optimizer
        )
        eps_now = epsilon(total_steps)
        print(f"  Restored total_steps={total_steps}, last episode={episode_offset}, ε={eps_now:.4f}")

    num_episodes = extra_episodes if extra_episodes is not None else EPISODES
    wins = [0, 0]   # wins[0]=p1, wins[1]=p2
    losses = []
    best_rating = -1.0
    best_path = os.path.join(CKPT_DIR, "dqn_best.pth")

    for episode in range(1, num_episodes + 1):
        board = Board()
        player = 1
        state = board.encode(player)
        mask = board.legal_action_mask(player)

        for _ in range(MAX_STEPS):
            if not mask.any():
                break
            action = select_action(board, player, policy_net, total_steps)
            next_board = board.apply_move(*board.action_to_move(action, player))
            winner = next_board.check_winner()
            done = winner != 0

            # Moving your own pawn can only complete your own line, so a
            # finished game is always a win for the mover.
            if done:
                reward = 1.0
                wins[player - 1] += 1
            else:
                reward = 0.0
                if shape_scale:
                    reward = shape_scale * (
                        board_score(next_board, player) - board_score(board, player))

            opponent = 3 - player
            next_state = next_board.encode(opponent)
            next_mask = (np.zeros(NUM_ACTIONS, dtype=bool) if done
                         else next_board.legal_action_mask(opponent))
            replay.push(state, action, reward, next_state, next_mask, float(done))

            if total_steps % TRAIN_EVERY == 0:
                loss = optimize(policy_net, target_net, optimizer, replay, augment=augment)
                if loss is not None:
                    losses.append(loss)
            if total_steps % TARGET_SYNC == 0:
                target_net.load_state_dict(policy_net.state_dict())

            total_steps += 1
            if done:
                break
            board, player, state, mask = next_board, opponent, next_state, next_mask

        abs_episode = episode_offset + episode
        if episode % 1000 == 0:
            avg_loss = sum(losses) / len(losses) if losses else float("nan")
            print(f"Episode {abs_episode:6d} | steps {total_steps:8d} | "
                  f"ε={epsilon(total_steps):.3f} | loss {avg_loss:.4f} | "
                  f"wins p1={wins[0]} p2={wins[1]}", flush=True)
            wins = [0, 0]
            losses = []

        if episode % CHECKPOINT_EVERY == 0 or episode == num_episodes:
            ckpt = os.path.join(CKPT_DIR, f"dqn_{abs_episode}.pth")
            save_checkpoint(ckpt, policy_net, target_net, optimizer, total_steps, abs_episode)
            scores = evaluate_net(policy_net)
            rating = sum(scores.values()) / len(scores)
            txt = "  ".join(f"d{d}={v * 100:.0f}%" for d, v in scores.items())
            print(f"  → saved {ckpt} | vs minimax {txt}", flush=True)
            if rating > best_rating:
                best_rating = rating
                save_checkpoint(best_path, policy_net, target_net, optimizer,
                                total_steps, abs_episode)
                print(f"  → new best (mean {rating * 100:.1f}%), copied to {best_path}")

    print(f"\nTraining complete. Best quick-eval checkpoint: {best_path} "
          f"(mean {best_rating * 100:.1f}% vs minimax {list(EVAL_DEPTHS)})")
    assets_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "assets")
    export_weights(best_path, os.path.join(assets_dir, "weights.npz"))
    print("Weights exported to assets/weights.npz")
    print("For a fuller check: python -m training.evaluate assets/weights.npz")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train the Neutreeko DQN agent.")
    parser.add_argument(
        "--resume", metavar="PATH",
        help="Path to a checkpoint .pth file to resume training from."
    )
    parser.add_argument(
        "--episodes", type=int, default=None,
        help=f"Number of additional episodes to run (default: {EPISODES})."
    )
    parser.add_argument("--shape-scale", type=float, default=SHAPE_SCALE,
                        help="Reward shaping scale (default 0 = off).")
    parser.add_argument("--no-augment", action="store_true",
                        help="Disable 8-fold symmetry augmentation.")
    parser.add_argument("--eps-decay", type=float, default=EPS_DECAY,
                        help=f"Epsilon decay constant in steps (default {EPS_DECAY}).")
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()
    train(resume_path=args.resume, extra_episodes=args.episodes,
          shape_scale=args.shape_scale, augment=not args.no_augment,
          eps_decay=args.eps_decay, seed=args.seed)
