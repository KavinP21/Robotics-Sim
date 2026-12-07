"""G1 punching task: target placement, fist kinematics, reachability and the hit rule."""

import itertools

import pytest

torch = pytest.importorskip("torch")

from envs import make  # noqa: E402
from envs.g1_punch import (  # noqa: E402
    ACTED, ACTION_SCALE, ARM_TIME, HIT_RADIUS, MIN_STRIKE_SPEED, TARGET_BOX, quat_yaw)

LEFT_ARM = [15, 16, 17, 18]


def facing_x(env):
    """Put every env upright at the origin facing +x, standing in its default pose."""
    env.reset()
    env.q.copy_(env.key_q.expand_as(env.q))
    env.q[:, 3:7] = torch.tensor([1.0, 0.0, 0.0, 0.0])
    env.qd.zero_()


def test_targets_spawn_in_the_box_in_front_of_the_robot():
    env = make("g1_punch", num_envs=256, seed=1)
    env.reset()
    yaw = quat_yaw(env.q[:, 3:7])
    d = env.target - env.q[:, :3]
    c, s = torch.cos(yaw), torch.sin(yaw)
    fwd, left = c * d[:, 0] + s * d[:, 1], -s * d[:, 0] + c * d[:, 1]
    (x0, x1), (y0, y1), (z0, z1) = TARGET_BOX
    assert yaw.std() > 1.0                                   # the robots really face different ways
    assert torch.all((fwd >= x0 - 1e-5) & (fwd <= x1 + 1e-5))
    assert torch.all((left >= y0 - 1e-5) & (left <= y1 + 1e-5))
    assert torch.all((env.target[:, 2] >= z0) & (env.target[:, 2] <= z1))


def test_fist_velocity_matches_finite_difference():
    env = make("g1_punch", num_envs=8, seed=0)
    facing_x(env)
    g = torch.Generator().manual_seed(0)
    env.q[:, 7:] += 0.3 * torch.randn(8, 29, generator=g)
    env.qd[:, 6:] = 2.0 * torch.randn(8, 29, generator=g)   # joints only: q advances linearly
    eps = 1e-3
    p0, v = env.fists(*env.physics.body_state(env.q, env.qd))
    q1 = env.q.clone()
    q1[:, 7:] += eps * env.qd[:, 6:]
    p1, _ = env.fists(*env.physics.body_state(q1, env.qd))
    torch.testing.assert_close((p1 - p0) / eps, v, atol=2e-2, rtol=2e-2)


def test_every_target_is_within_reach_of_the_actions():
    """Sample the left arm's commanded poses (actions in [-1, 1], clipped to the
    actuators' ctrlrange as the sim does); every point of the target box has to be within
    HIT_RADIUS of some left fist position or, mirrored, a right one. Kinematics only:
    whether the PD gains get it there is for training."""
    n = 8000
    env = make("g1_punch", num_envs=n, seed=0)
    facing_x(env)
    scale = torch.tensor([ACTION_SCALE[ACTED.index(j)] for j in LEFT_ARM])
    a = torch.rand(n, 4, generator=torch.Generator().manual_seed(0)) * 2 - 1
    q = env.q.clone()
    lo, hi = (torch.as_tensor(env.model.act_ctrlrange[LEFT_ARM, k], dtype=torch.float32) for k in (0, 1))
    q[:, [7 + j for j in LEFT_ARM]] = torch.minimum(torch.maximum(env.default_q[LEFT_ARM] + scale * a, lo), hi)
    fists, _ = env.fists(*env.physics.body_state(q, env.qd))
    P = fists[:, 0]
    pts = torch.tensor(list(itertools.product(*[(lo, (lo + hi) / 2, hi) for lo, hi in TARGET_BOX])))
    pts[:, :2] += env.q[0, :2]
    mirrored = pts * torch.tensor([1.0, -1.0, 1.0])
    miss = torch.minimum(torch.cdist(pts, P).min(1).values, torch.cdist(mirrored, P).min(1).values)
    assert miss.max() < 0.6 * HIT_RADIUS


def test_guard_pose_keeps_fists_out_of_the_box():
    """The target box starts beyond the guard, so every hit is an actual strike."""
    env = make("g1_punch", num_envs=1, seed=0)
    facing_x(env)
    fists, _ = env.fists(*env.physics.body_state(env.q, env.qd))
    assert torch.all(fists[0, :, 0] < TARGET_BOX[0][0] - 0.05)
    assert torch.all(fists[0, :, 2] > 1.0)


def strike(env, elbow_speed, ahead=0.03):
    """Left elbow turning at elbow_speed, target `ahead` m in front of the left fist along
    the way it's moving (or along +x when it isn't); returns reward and log."""
    facing_x(env)
    env.qd[:, 6 + 18] = elbow_speed
    fists, v = env.fists(*env.physics.body_state(env.q, env.qd))
    direction = v[:, 0] / v[:, 0].norm(dim=1, keepdim=True) if elbow_speed else torch.tensor([[1.0, 0, 0]])
    env.target.copy_(fists[:, 0] + ahead * direction)
    env.target_timer.fill_(ARM_TIME)
    env.hit_ema.zero_()
    reward, fell, log = env.reward_and_termination(torch.zeros(env.num_envs, env.act_dim))
    assert not fell.any()
    return reward, log


def test_a_slow_touch_is_not_a_hit():
    env = make("g1_punch", num_envs=2, seed=0)
    reward, log = strike(env, elbow_speed=0.0)
    assert torch.all(log["hit_rate"] == 0) and torch.all(reward < 0.1)


def test_a_fast_strike_is_a_hit_and_moves_the_target():
    env = make("g1_punch", num_envs=2, seed=0)
    facing_x(env)
    env.qd[:, 6 + 18] = 1.0
    _, v = env.fists(*env.physics.body_state(env.q, env.qd))
    elbow_speed = 1.5 * MIN_STRIKE_SPEED / v[0, 0].norm().item()      # fist at 1.5 m/s
    reward, log = strike(env, elbow_speed)
    fist = env.fists(*env.physics.body_state(env.q, env.qd))[0][:, 0]
    assert torch.all(log["hit_rate"] > 0) and torch.all(reward > env.hit_bonus)
    assert torch.all((env.target - fist).norm(dim=1) > 1e-3)          # a fresh target was spawned


def test_a_fast_swing_away_from_the_target_is_not_a_hit():
    env = make("g1_punch", num_envs=2, seed=0)
    facing_x(env)
    env.qd[:, 6 + 18] = 1.0
    _, v = env.fists(*env.physics.body_state(env.q, env.qd))
    elbow_speed = 1.5 * MIN_STRIKE_SPEED / v[0, 0].norm().item()
    _, log = strike(env, elbow_speed, ahead=-0.03)                    # target behind the fist
    assert torch.all(log["hit_rate"] == 0)


def test_a_strike_with_a_foot_in_the_air_is_not_a_hit():
    env = make("g1_punch", num_envs=2, seed=0)
    facing_x(env)
    env.qd[:, 6 + 18] = 1.0
    _, v = env.fists(*env.physics.body_state(env.q, env.qd))
    elbow_speed = 1.5 * MIN_STRIKE_SPEED / v[0, 0].norm().item()
    env.key_q[2] += 0.05                                              # whole robot 5 cm up: feet off the floor
    _, log = strike(env, elbow_speed)
    assert torch.all(log["hit_rate"] == 0)


def test_a_fall_wipes_the_hit_record():
    env = make("g1_punch", num_envs=2, seed=0)
    facing_x(env)
    env.hit_ema.fill_(0.9)
    env.q[:, 2] = 0.3                                                 # pelvis on the floor
    _, fell, log = env.reward_and_termination(torch.zeros(2, env.act_dim))
    assert fell.all() and torch.all(log["hit_rate"] == 0)


def test_a_target_cant_be_hit_before_it_is_armed():
    env = make("g1_punch", num_envs=2, seed=0)
    facing_x(env)
    env.qd[:, 6 + 18] = 1.0
    _, v = env.fists(*env.physics.body_state(env.q, env.qd))
    elbow_speed = 1.5 * MIN_STRIKE_SPEED / v[0, 0].norm().item()
    facing_x(env)
    env.qd[:, 6 + 18] = elbow_speed
    fists, v = env.fists(*env.physics.body_state(env.q, env.qd))
    env.target.copy_(fists[:, 0] + 0.03 * v[:, 0] / v[:, 0].norm(dim=1, keepdim=True))
    env.target_timer.zero_()
    env.hit_ema.zero_()
    _, _, log = env.reward_and_termination(torch.zeros(2, env.act_dim))
    assert torch.all(log["hit_rate"] == 0)


def test_sliding_the_whole_body_is_not_a_punch():
    """Every joint still, pelvis moving forward at 1.5 m/s into a target at the fist."""
    env = make("g1_punch", num_envs=2, seed=0)
    facing_x(env)
    env.qd[:, 0] = 1.5
    fists, _ = env.fists(*env.physics.body_state(env.q, env.qd))
    env.target.copy_(fists[:, 0] + torch.tensor([0.03, 0.0, 0.0]))
    env.target_timer.fill_(ARM_TIME)
    env.hit_ema.zero_()
    _, _, log = env.reward_and_termination(torch.zeros(2, env.act_dim))
    assert torch.all(log["hit_rate"] == 0)


def test_the_striking_fist_counts_even_if_the_other_is_closer():
    """Right fist 6 cm out and closing fast, still left fist 3 cm away: a hit."""
    env = make("g1_punch", num_envs=1, seed=0)
    facing_x(env)
    target = env.q[0, :3] + torch.tensor([0.35, 0.0, 0.3])
    pos = torch.stack([target + torch.tensor([0.0, 0.03, 0.0]), target - torch.tensor([0.06, 0.0, 0.0])])[None]
    vel = torch.tensor([[[0.0, 0.0, 0.0], [2.67, 0.0, 0.0]]])
    env.fists = lambda *_: (pos, vel)
    env.target[0] = target
    env.target_timer.fill_(ARM_TIME)
    env.hit_ema.zero_()
    _, _, log = env.reward_and_termination(torch.zeros(1, env.act_dim))
    assert log["hit_rate"][0] > 0


class _StandStill:
    """A 'policy' that holds the guard pose."""
    def act(self, obs, deterministic=True):
        return torch.zeros(obs.shape[0], 23)


def test_punch_eval_counts_every_target():
    from tools.punch_eval import evaluate, passes
    r = evaluate(_StandStill(), envs=4)
    # never punching: every target times out, ~13 per robot in a 20 s episode
    assert r["targets"] == r["hits"] + r["misses"]
    assert r["targets"] >= 4 * 13 and r["hits"] == 0
    assert not passes(r)
    assert passes({"hit_rate": 0.8, "falls_per_min": 0.0}) and not passes({"hit_rate": 0.8, "falls_per_min": 5.0})


def test_punch_success_needs_full_episodes():
    """Training success for punching also needs episodes that don't end in falls."""
    from rl.configs import CONFIGS
    assert CONFIGS["g1_punch"].require["ep_length"] >= 0.9 * make("g1_punch", num_envs=1).max_episode_steps
