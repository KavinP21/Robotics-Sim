"""Unitree G1 locomotion: track a commanded forward / sideways / turning velocity.

The policy drives the 12 leg joints through the file's position actuators (Menagerie MJX
gains): ctrl = default pose + ACTION_SCALE * action. Waist and arms hold the default pose.

Observations are things the real robot measures, and are computed by `observe()` from
(q, qd) alone so the same function runs on MuJoCo state for sim-to-sim replay.
"""

import math
from pathlib import Path

import torch

from .ant import quat_rotate_inverse
from .base import VecEnv
from .g1_reward import RewardWeights, compute_rewards

ASSETS = Path(__file__).resolve().parents[1] / "assets"
SCENE = ASSETS / "unitree_g1/scene_mjx.xml"

# rad per unit action. With the file's soft gains (kp 75, ankles 20) the legs sag under
# body weight, and at 0.25 a fully flexed leg lifted its foot ~6 mm: stepping wasn't
# reachable at all. At 0.5 the same action lifts it ~4 cm (tests/test_g1_reward.py).
ACTION_SCALE = 0.5
GAIT_PERIOD = 0.8           # s, full left-right cycle
COMMAND_RESAMPLE = 5.0      # s
NUM_LEG = 12


def action_to_ctrl(a, default_ctrl):
    """Leg actions become PD target offsets; waist and arms stay at the default pose."""
    target = default_ctrl.expand(a.shape[0], -1).clone()
    target[:, :NUM_LEG] += ACTION_SCALE * a
    return target


def observe(q, qd, last_action, command, phase, default_q):
    """[B, 81]: gyro (3), projected gravity (3), command (3), joint pos - default (29),
    joint vel (29), last action (12), gait clock (2). q/qd use MuJoCo's qpos/qvel layout."""
    quat = q[:, 3:7]
    gravity = torch.tensor([0.0, 0.0, -1.0], device=q.device, dtype=q.dtype).expand(q.shape[0], 3)
    return torch.cat([
        0.25 * qd[:, 3:6],                          # body-frame angular velocity (IMU gyro)
        quat_rotate_inverse(quat, gravity),         # IMU orientation as gravity direction
        command * torch.tensor([2.0, 2.0, 0.25], device=q.device),
        q[:, 7:] - default_q,
        0.05 * qd[:, 6:],
        last_action,
        torch.stack([torch.sin(2 * math.pi * phase), torch.cos(2 * math.pi * phase)], 1),
    ], 1)


class G1(VecEnv):
    model_path = str(SCENE)
    max_episode_steps = 1000            # 20 s
    obs_dim = 3 + 3 + 3 + 29 + 29 + NUM_LEG + 2
    act_dim = NUM_LEG

    # command ranges [lo, hi] for vx, vy, wz
    command_ranges = ((-0.5, 1.0), (-0.3, 0.3), (-0.8, 0.8))
    standing_fraction = 0.1             # share of commands that are exactly zero
    target_height = 0.75

    def __init__(self, num_envs, device="cpu", backend="kernel", params=None, seed=0, randomize=False,
                 push=False, weights: RewardWeights | None = None):
        super().__init__(num_envs, device, backend, params, seed)
        m, f = self.model, dict(device=self.device, dtype=torch.float32)
        self.default_q = torch.as_tensor(m.keyframes["knees_bent"][7:], **f)
        self.key_q = torch.as_tensor(m.keyframes["knees_bent"], **f)
        self.weights = weights or RewardWeights()
        self.randomize, self.push = randomize, push
        self.fixed_command = None           # [3] tensor: evaluation with a set command
        self.scale = torch.ones(num_envs, 4, **f) if randomize else None

        self.command = torch.zeros(num_envs, 3, **f)
        self.command_timer = torch.zeros(num_envs, **f)
        self.phase = torch.zeros(num_envs, **f)
        self.feet = torch.as_tensor([m.body_name.index("left_ankle_roll_link"),
                                     m.body_name.index("right_ankle_roll_link")], device=self.device)
        foot_spheres = [(m.sphere_body == int(b)).nonzero()[0] for b in self.feet.cpu()]
        self.foot_sphere_pos = [torch.as_tensor(m.sphere_pos[s], **f) for s in foot_spheres]
        self.foot_sphere_r = [torch.as_tensor(m.sphere_radius[s], **f) for s in foot_spheres]
        self.kp = torch.as_tensor(m.act_kp, **f)
        self.kv = torch.as_tensor(m.act_kv, **f)
        self.force_hi = torch.as_tensor(m.act_forcerange[:, 1], **f)

    # ---- episode setup ---------------------------------------------------------------

    def sample_initial_state(self, n):
        q = self.key_q.expand(n, -1).clone()
        q[:, 7:] += self.uniform(-0.05, 0.05, n, self.model.nq - 7)
        yaw = self.uniform(-math.pi, math.pi, n)
        q[:, 3] = torch.cos(yaw / 2)
        q[:, 6] = torch.sin(yaw / 2)
        qd = torch.zeros(n, self.model.nv, device=self.device)
        qd[:, :6] = self.uniform(-0.2, 0.2, n, 6)
        return q, qd

    def sample_commands(self, n):
        if self.fixed_command is not None:
            return self.fixed_command.expand(n, 3).clone()
        c = torch.stack([self.uniform(lo, hi, n) for lo, hi in self.command_ranges], 1)
        still = self.rand(n) < self.standing_fraction
        return torch.where(still[:, None], torch.zeros_like(c), c)

    def on_reset(self, mask):
        m = mask[:, None]
        self.command.copy_(torch.where(m, self.sample_commands(self.num_envs), self.command))
        self.command_timer.masked_fill_(mask, 0.0)
        self.phase.copy_(torch.where(mask, self.rand(self.num_envs), self.phase))
        if self.randomize:
            lo = torch.tensor([0.5, 0.4, 0.85, 0.9], device=self.device)
            hi = torch.tensor([2.0, 1.25, 1.15, 1.1], device=self.device)
            new = lo + (hi - lo) * self.rand(self.num_envs, 4)
            self.scale.copy_(torch.where(m, new, self.scale))

    # ---- step ------------------------------------------------------------------------

    def set_command(self, cmd):
        """Hold every env at command `cmd` (vx, vy, wz) until called again with None."""
        if cmd is None:
            self.fixed_command = None
            return
        self.fixed_command = torch.as_tensor(cmd, dtype=torch.float32, device=self.device)
        self.command.copy_(self.fixed_command.expand_as(self.command))
        self.command_timer.zero_()

    def action_to_ctrl(self, a):
        return action_to_ctrl(a, self.default_q[:self.model.nu])

    def observe(self):
        return observe(self.q, self.qd, self.last_action, self.command, self.phase, self.default_q)

    def foot_contact(self, xpos, xrot):
        """Per foot: in contact (bool) and height of its lowest point."""
        heights = []
        for k, b in enumerate(self.feet):
            centers = xpos[:, b, None] + (xrot[:, b, None] @ self.foot_sphere_pos[k][..., None])[..., 0]
            heights.append((centers[..., 2] - self.foot_sphere_r[k]).min(1).values)
        h = torch.stack(heights, 1) - (self.model.ground_z or 0.0)
        return h < 0.005, h

    def reward_and_termination(self, a):
        dt = self.params.control_dt
        xpos, xrot, xvel = self.physics.body_state(self.q, self.qd)
        contact, foot_h = self.foot_contact(xpos, xrot)

        # torque the PD actuators produced this step (approx: end-of-step state)
        qj, qdj = self.q[:, 7:7 + self.model.nu], self.qd[:, 6:6 + self.model.nu]
        tau = (self.kp * (self.ctrl - qj) - self.kv * qdj).clamp(-self.force_hi, self.force_hi)

        reward, terms = compute_rewards(
            self.weights, q=self.q, qd=self.qd, command=self.command, action=a, last_action=self.last_action,
            tau=tau, contact=contact, foot_height=foot_h,
            foot_vel=xvel[:, self.feet, 3:], default_q=self.default_q, target_height=self.target_height,
            phase=self.phase, dt=dt)

        up = 1.0 - 2.0 * (self.q[:, 4] ** 2 + self.q[:, 5] ** 2)
        fell = (self.q[:, 2] < 0.45) | (up < 0.5)
        reward = reward - self.weights.termination * fell.float()

        # clocks, command resampling, pushes
        self.phase.copy_(torch.remainder(self.phase + dt / GAIT_PERIOD, 1.0))
        self.command_timer += dt
        resample = self.command_timer >= COMMAND_RESAMPLE
        self.command.copy_(torch.where(resample[:, None], self.sample_commands(self.num_envs), self.command))
        self.command_timer.masked_fill_(resample, 0.0)
        if self.push:
            kick = (self.rand(self.num_envs) < dt / 4.0)[:, None]          # about once every 4 s
            self.qd[:, :2] += kick * self.uniform(-0.5, 0.5, self.num_envs, 2)

        terms["tracking_error"] = (self.command[:, :2] - quat_rotate_inverse(self.q[:, 3:7], self.qd[:, :3])[:, :2]
                                   ).norm(dim=1)
        terms["feet_air"] = (~contact).float().mean(1)          # share of feet off the ground
        return reward, fell, terms


class G1Stand(G1):
    """Same robot, zero command: hold the pose, recover from pushes."""

    command_ranges = ((0.0, 0.0), (0.0, 0.0), (0.0, 0.0))
    standing_fraction = 1.0
