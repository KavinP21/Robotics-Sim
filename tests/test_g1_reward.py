"""G1 reward shaping: stepping on the gait clock has to pay more than standing still.

Two earlier versions of the reward left a standing robot better off than a stepping one
(an air-time bonus the gait could never reach, then a swing-height penalty that charged a
foot for leaving the ground before it got to 8 cm), and PPO settled on shuffling. These
check that incentive directly on synthetic states, without training anything.
"""

import pytest

torch = pytest.importorskip("torch")

from envs import make  # noqa: E402
from envs.g1_reward import (  # noqa: E402
    STANCE, SWING_HEIGHT, RewardWeights, compute_rewards, foot_height_target, stance_mask)

WALK = (0.5, 0.0, 0.0)

N = 400
PHASE = torch.arange(N, dtype=torch.float32) / N        # one full gait cycle


def reward_for(foot_height, contact, phase=PHASE, command=WALK):
    """Reward of a robot at the default pose with the given feet (body velocity zero, so
    the velocity terms are the same either way)."""
    n = phase.shape[0]
    q = torch.zeros(n, 7 + 29)
    q[:, 2], q[:, 3] = 0.75, 1.0
    zeros = lambda *s: torch.zeros(n, *s)               # noqa: E731
    r, _ = compute_rewards(
        RewardWeights(), q=q, qd=zeros(6 + 29), command=torch.tensor(command).expand(n, 3), action=zeros(12),
        last_action=zeros(12),
        tau=zeros(29), contact=contact, foot_height=foot_height, foot_vel=zeros(2, 3),
        default_q=torch.zeros(29), target_height=0.75, phase=phase, dt=1.0)
    return r


def test_foot_target_shape():
    h = foot_height_target(PHASE)
    stance = stance_mask(PHASE)
    assert torch.all(h[stance] == 0) and torch.all(h[~stance] >= 0)
    assert h[:, 0].max() == pytest.approx(SWING_HEIGHT, abs=1e-3)
    apex = PHASE[h[:, 0].argmax()]
    assert apex == pytest.approx(STANCE + (1 - STANCE) / 2, abs=2.0 / N)
    # right leg is the left leg half a cycle later
    torch.testing.assert_close(h[:, 1], torch.roll(h[:, 0], N // 2))
    # smooth: no jumps at lift-off or touch-down
    assert (h[1:, 0] - h[:-1, 0]).abs().max() < 2e-3


def test_stepping_on_the_clock_beats_standing_still():
    target = foot_height_target(PHASE)
    stepping = reward_for(target, contact=target <= 0)
    standing = reward_for(torch.zeros(N, 2), contact=torch.ones(N, 2, dtype=torch.bool))
    # averaged over the cycle, worth about a quarter of the walking-speed reward
    assert stepping.mean() - standing.mean() > 0.25 * RewardWeights().track_lin_vel


def test_standing_still_beats_stepping_when_told_to_stand():
    """Zero command (and the g1_stand task): the gait clock is off and both feet down wins."""
    target = foot_height_target(PHASE)
    stepping = reward_for(target, contact=target <= 0, command=(0.0, 0.0, 0.0))
    standing = reward_for(torch.zeros(N, 2), contact=torch.ones(N, 2, dtype=torch.bool), command=(0.0, 0.0, 0.0))
    assert standing.mean() > stepping.mean() + 0.1


def test_a_small_lift_already_pays():
    """Mid-swing, a foot 2 cm up must beat a foot left on the ground."""
    phase = torch.full((1,), STANCE + (1 - STANCE) / 2)
    on_ground = torch.tensor([[0.0, 0.0]])
    lifted = torch.tensor([[0.02, 0.0]])
    r_ground = reward_for(on_ground, torch.tensor([[True, True]]), phase)
    r_lift = reward_for(lifted, torch.tensor([[False, True]]), phase)
    assert r_lift > r_ground


def test_the_action_range_can_lift_a_foot():
    """Flexing the left hip, knee and ankle as far as the actions go, with no weight
    shift, has to get the foot well off the ground. Stepping is impossible otherwise,
    whatever the reward says."""
    env = make("g1", num_envs=1, seed=0)
    env.push = False
    env.reset()
    env.q.copy_(env.key_q[None])
    env.q[0, 3:7] = torch.tensor([1.0, 0.0, 0.0, 0.0])
    env.qd.zero_()
    a = torch.zeros(1, env.act_dim)
    for _ in range(25):                                     # settle on both feet
        env.step(a)
    a[0, 0], a[0, 3], a[0, 4] = -1.0, 1.0, -1.0             # hip pitch, knee, ankle pitch
    lift = 0.0
    for _ in range(40):
        env.step(a)
        _, h = env.foot_contact(*env.physics.body_state(env.q, env.qd)[:2])
        lift = max(lift, float(h[0, 0]))
    assert lift > 0.4 * SWING_HEIGHT
