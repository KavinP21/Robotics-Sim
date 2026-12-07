"""Unitree G1 striking: punch targets that appear in front of it without falling over.

A target (a point in the world) appears somewhere in a box in front of the robot's chest.
It counts as hit when a fist gets within HIT_RADIUS of it while the arm drives it *toward*
the target at MIN_STRIKE_SPEED or more (fist velocity relative to the torso, so sliding
or twisting the whole body doesn't count). Each fist is tested on its own. A slow reach
that ends at the target doesn't count, and neither does an arm swinging past it. A hit
also needs the robot set (both feet down, pelvis within ~25 degrees of upright), and a new
target can't be hit for its first ARM_TIME, so the fist has to come back between punches.
After a hit, or TARGET_TIME without one, a new target appears.

The policy drives legs, waist, shoulders and elbows (23 joints) through the same position
actuators as the walking task; wrists hold their default. The arms' default pose is a
guard (fists up at chin height, ~0.2 m in front of the pelvis) and they get a bigger
action scale: from the guard, a straight punch needs more than a radian at the elbow.
With these numbers every point of TARGET_BOX is within 5 cm of a fist position the
actions can command (checked in tests/test_g1_punch.py).

`hit_rate` (logged every step) is a running average of target outcomes per env, 1 for a
hit and 0 for a miss, over roughly the last five targets. A fall wipes it to 0: without
that, a policy that lands a couple of punches and falls over scored above the threshold
on a laptop smoke test (episodes ~1 s long, hit rate 0.77).
"""

import torch

from .ant import quat_rotate_inverse
from .g1 import G1

LEGS = list(range(12))
WAIST = [12, 13, 14]
ARMS = [15, 16, 17, 18, 22, 23, 24, 25]       # shoulder pitch / roll / yaw, elbow; left then right
ACTED = LEGS + WAIST + ARMS
ACTION_SCALE = [0.25] * 15 + [1.25] * 8
GUARD = {15: -0.3, 16: 0.2, 17: 0.0, 18: -0.9,          # left shoulder pitch / roll / yaw, elbow
         22: -0.3, 23: -0.2, 24: 0.0, 25: -0.9}         # right

TARGET_TIME = 1.5                  # s per target
HIT_RADIUS = 0.08                  # m, fist center to target
MIN_STRIKE_SPEED = 1.0             # m/s, fist toward the target, relative to the torso
ARM_TIME = 0.25                    # s; a new target can't be hit before this (pull back first)
HIT_EMA = 0.2
# target box: x forward of the pelvis and y to its left (heading frame), z above the ground
TARGET_BOX = ((0.30, 0.42), (-0.20, 0.20), (0.85, 1.15))
FIST = (0.15, 0.02)                # knuckle sphere in the wrist_yaw_link frame: x, |y|


def quat_yaw(quat):
    w, x, y, z = quat.unbind(-1)
    return torch.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


class G1Punch(G1):
    max_episode_steps = 1000            # 20 s, ~13 targets
    act_dim = len(ACTED)
    obs_dim = 3 + 3 + 29 + 29 + len(ACTED) + 3 + 1

    reach_sigma = 0.04                  # m^2
    hit_bonus = 2.0                     # + 0.5 per m/s of closing speed, paid once per hit
    fall_penalty = 30.0                 # ~10 hits' worth: lunge-and-fall must never pay

    def __init__(self, num_envs, device="cpu", backend="kernel", params=None, seed=0, randomize=False,
                 push=False, weights=None):
        super().__init__(num_envs, device, backend, params, seed, randomize, push, weights)
        f = dict(device=self.device, dtype=torch.float32)
        m = self.model
        self.acted = torch.as_tensor(ACTED, device=self.device)
        self.action_scale = torch.as_tensor(ACTION_SCALE, **f)
        self.hands = torch.as_tensor([m.body_name.index("left_wrist_yaw_link"),
                                      m.body_name.index("right_wrist_yaw_link")], device=self.device)
        self.torso = m.body_name.index("torso_link")
        self.fist_local = torch.tensor([[FIST[0], -FIST[1], 0.0], [FIST[0], FIST[1], 0.0]], **f)
        for j, v in GUARD.items():
            self.default_q[j] = v
            self.key_q[7 + j] = v
        self.target = torch.zeros(num_envs, 3, **f)
        self.target_timer = torch.zeros(num_envs, **f)
        self.hit_ema = torch.zeros(num_envs, **f)
        # running totals per env, for tools/punch_eval.py
        self.targets_total = torch.zeros(num_envs, **f)
        self.hits_total = torch.zeros(num_envs, **f)
        self.falls_total = torch.zeros(num_envs, **f)

    # ---- targets -----------------------------------------------------------------------

    def spawn_targets(self, mask):
        n = self.num_envs
        (x0, x1), (y0, y1), (z0, z1) = TARGET_BOX
        x, y, z = self.uniform(x0, x1, n), self.uniform(y0, y1, n), self.uniform(z0, z1, n)
        yaw = quat_yaw(self.q[:, 3:7])
        c, s = torch.cos(yaw), torch.sin(yaw)
        t = torch.stack([self.q[:, 0] + c * x - s * y, self.q[:, 1] + s * x + c * y, z], 1)
        self.target.copy_(torch.where(mask[:, None], t, self.target))
        self.target_timer.masked_fill_(mask, 0.0)

    def fists(self, xpos, xrot, xvel):
        """World position and velocity of both knuckle points, [B, 2, 3] each."""
        R = xrot[:, self.hands]
        r = (R @ self.fist_local[..., None])[..., 0]
        pos = xpos[:, self.hands] + r
        vel = xvel[:, self.hands, 3:] + torch.cross(xvel[:, self.hands, :3], r, dim=-1)
        return pos, vel

    def arm_velocity(self, xpos, xvel, fist_pos, fist_vel):
        """Fist velocity relative to the torso (what the shoulders and elbows add): the
        world velocity minus that of a point fixed to the torso at the fist's position.
        Moving the whole body forward, or twisting at the waist, doesn't count."""
        w, v = xvel[:, self.torso, None, :3], xvel[:, self.torso, None, 3:]
        carried = v + torch.cross(w.expand_as(fist_pos), fist_pos - xpos[:, self.torso, None], dim=-1)
        return fist_vel - carried

    # ---- env hooks ---------------------------------------------------------------------

    def on_reset(self, mask):
        super().on_reset(mask)
        self.command.masked_fill_(mask[:, None], 0.0)
        self.spawn_targets(mask)

    def action_to_ctrl(self, a):
        target = self.default_q[:self.model.nu].expand(a.shape[0], -1).clone()
        target[:, self.acted] += self.action_scale * a
        return target

    def observe(self):
        quat = self.q[:, 3:7]
        gravity = torch.tensor([0.0, 0.0, -1.0], device=self.device).expand(self.num_envs, 3)
        return torch.cat([
            0.25 * self.qd[:, 3:6],
            quat_rotate_inverse(quat, gravity),
            self.q[:, 7:] - self.default_q,
            0.05 * self.qd[:, 6:],
            self.last_action,
            quat_rotate_inverse(quat, self.target - self.q[:, :3]),       # target in the pelvis frame
            (1.0 - self.target_timer / TARGET_TIME)[:, None],
        ], 1)

    def reward_and_termination(self, a):
        dt = self.params.control_dt
        xpos, xrot, xvel = self.physics.body_state(self.q, self.qd)
        contact, _ = self.foot_contact(xpos, xrot)
        fist_pos, fist_vel = self.fists(xpos, xrot, xvel)

        # each fist on its own: distance to the target and arm-driven speed toward it
        to_target = self.target[:, None] - fist_pos                   # [B, 2, 3]
        dist_lr = to_target.norm(dim=-1)
        toward = to_target / dist_lr.clamp(min=1e-6)[..., None]
        closing_lr = (self.arm_velocity(xpos, xvel, fist_pos, fist_vel) * toward).sum(-1)
        up = 1.0 - 2.0 * (self.q[:, 4] ** 2 + self.q[:, 5] ** 2)          # cos(pelvis tilt)
        set_ = contact.all(1) & (up > 0.9)
        armed = self.target_timer >= ARM_TIME
        strike_lr = (dist_lr < HIT_RADIUS) & (closing_lr >= MIN_STRIKE_SPEED)
        hit = strike_lr.any(1) & set_ & armed
        strike_speed = (closing_lr * strike_lr.float()).max(1).values
        # shaping follows the nearer fist
        dist, near = dist_lr.min(1)
        closing = closing_lr.gather(1, near[:, None])[:, 0]

        quat = self.q[:, 3:7]
        v_body = quat_rotate_inverse(quat, self.qd[:, :3])
        w_body = self.qd[:, 3:6]
        gravity = torch.tensor([0.0, 0.0, -1.0], device=self.device).expand(self.num_envs, 3)
        proj_g = quat_rotate_inverse(quat, gravity)
        qj, qdj = self.q[:, 7:7 + self.model.nu], self.qd[:, 6:6 + self.model.nu]
        tau = (self.kp * (self.ctrl - qj) - self.kv * qdj).clamp(-self.force_hi, self.force_hi)
        hips = torch.tensor([1, 2, 7, 8], device=self.device)
        foot_vel = xvel[:, self.feet, 3:]

        shaped = (
            1.0 * torch.exp(-dist ** 2 / self.reach_sigma)                      # get a fist near it
            + 0.3 * closing.clamp(0.0, 3.0) * torch.exp(-dist ** 2 / 0.25)      # moving at it, when close
            - 2.0 * v_body[:, 2] ** 2
            - 0.05 * (w_body[:, :2] ** 2).sum(1)
            - 1.0 * (proj_g[:, :2] ** 2).sum(1)
            - 10.0 * (self.q[:, 2] - self.target_height) ** 2
            - 0.005 * ((a - self.last_action) ** 2).sum(1)
            - 1e-5 * (tau ** 2).sum(1)
            - 1.0 * (~contact).float().sum(1)                                   # keep both feet down
            - 0.25 * ((foot_vel[..., :2] ** 2).sum(-1) * contact.float()).sum(1)
            - 0.5 * ((self.q[:, 7 + hips] - self.default_q[hips]) ** 2).sum(1)
            + 0.15
        )
        reward = shaped * dt + hit.float() * (self.hit_bonus + 0.5 * strike_speed.clamp(max=4.0))

        fell = (self.q[:, 2] < 0.45) | (up < 0.5)
        reward = reward - self.fall_penalty * fell.float()

        # target bookkeeping: a hit or a time-out ends this target and spawns the next
        self.target_timer += dt
        missed = (self.target_timer >= TARGET_TIME) | fell          # a fall loses the current target
        hit = hit & ~fell
        done = hit | missed
        self.hit_ema.copy_(torch.where(done, (1 - HIT_EMA) * self.hit_ema + HIT_EMA * hit.float(), self.hit_ema))
        self.hit_ema.masked_fill_(fell, 0.0)
        self.targets_total += done.float()
        self.hits_total += hit.float()
        self.falls_total += fell.float()
        self.spawn_targets(done)
        if self.push:
            kick = (self.rand(self.num_envs) < dt / 4.0)[:, None]
            self.qd[:, :2] += kick * self.uniform(-0.5, 0.5, self.num_envs, 2)

        log = {"hit_rate": self.hit_ema.clone(), "hits_per_s": hit.float() / dt, "reach_dist": dist,
               "strike_speed": strike_speed * hit.float()}
        return reward, fell, log

    def markers(self):
        """Things to draw in a rendered video: [(position [3], radius, rgba)] for env 0."""
        return [(self.target[0].tolist(), HIT_RADIUS * 0.6, (0.9, 0.2, 0.2, 0.8))]

