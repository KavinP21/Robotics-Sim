"""Ant walking forward along +x."""

from pathlib import Path

import torch

from .base import VecEnv

ASSETS = Path(__file__).resolve().parents[1] / "assets"


def quat_rotate_inverse(quat, v):
    """Rotate world vectors v [B, 3] into the frame of unit quaternions quat [B, 4] (wxyz)."""
    w, xyz = quat[:, :1], quat[:, 1:]
    t = 2.0 * torch.cross(xyz, v, dim=1)
    return v - w * t + torch.cross(xyz, t, dim=1)


class Ant(VecEnv):
    model_path = str(ASSETS / "ant/ant.xml")
    max_episode_steps = 1000
    obs_dim = 13 + 14 + 8
    act_dim = 8

    def sample_initial_state(self, n):
        key = torch.as_tensor(self.model.keyframes["home"], dtype=torch.float32, device=self.device)
        q = key.expand(n, -1).clone()
        q[:, 7:] += self.uniform(-0.1, 0.1, n, 8)
        qd = 0.1 * self.randn(n, self.model.nv)
        return q, qd

    def action_to_ctrl(self, a):
        return a

    def observe(self):
        quat = self.q[:, 3:7]
        v_body = quat_rotate_inverse(quat, self.qd[:, :3])
        return torch.cat([self.q[:, 2:3], quat, self.q[:, 7:],                      # 13
                          v_body, self.qd[:, 3:6], 0.1 * self.qd[:, 6:],              # 14
                          self.last_action], 1)                                       # 8

    def reward_and_termination(self, a):
        z = self.q[:, 2]
        up = 1.0 - 2.0 * (self.q[:, 4] ** 2 + self.q[:, 5] ** 2)      # world z of the torso z axis
        fell = (z < 0.26) | (up < 0.3)
        forward = self.qd[:, 0]
        ctrl_cost = 0.05 * (a ** 2).sum(1)
        reward = forward + 0.5 - ctrl_cost
        return reward, fell, {"forward_vel": forward}
