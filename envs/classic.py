"""Pendulum swing-up and CartPole balance, the first two rungs of the curriculum."""

import math
from pathlib import Path

import torch

from sim.params import SimParams

from .base import VecEnv

ASSETS = Path(__file__).resolve().parents[1] / "assets"


def wrap(a):
    return torch.remainder(a + math.pi, 2 * math.pi) - math.pi


class Pendulum(VecEnv):
    """Torque-limited swing-up: gravity torque at horizontal (4.9 N m) is more than the
    motor can give (2 N m), so it has to pump energy."""

    model_path = str(ASSETS / "test_models/pendulum.xml")
    max_episode_steps = 200
    obs_dim, act_dim = 3, 1

    @classmethod
    def default_params(cls):
        return SimParams(dt=0.002, substeps=10)       # 50 Hz control

    def sample_initial_state(self, n):
        q = self.uniform(-math.pi, math.pi, n, 1)
        qd = self.uniform(-1.0, 1.0, n, 1)
        return q, qd

    def action_to_ctrl(self, a):
        return 2.0 * a

    def observe(self):
        th, thd = self.q[:, 0], self.qd[:, 0]
        return torch.stack([torch.cos(th), torch.sin(th), 0.1 * thd], 1)

    def reward_and_termination(self, a):
        err = wrap(self.q[:, 0] - math.pi)        # hanging down at 0, upright at pi
        cost = err ** 2 + 0.1 * self.qd[:, 0] ** 2 + 0.001 * (2.0 * a[:, 0]) ** 2
        upright = (err.abs() < 0.2).float()
        return -cost, torch.zeros_like(cost, dtype=torch.bool), {"upright": upright}


class CartPole(VecEnv):
    model_path = str(ASSETS / "test_models/cartpole.xml")
    max_episode_steps = 500
    obs_dim, act_dim = 5, 1

    @classmethod
    def default_params(cls):
        return SimParams(dt=0.002, substeps=10)

    def sample_initial_state(self, n):
        q = self.uniform(-0.05, 0.05, n, 2)
        qd = self.uniform(-0.05, 0.05, n, 2)
        return q, qd

    def action_to_ctrl(self, a):
        return a

    def observe(self):
        x, th = self.q[:, 0], self.q[:, 1]
        return torch.stack([x, torch.cos(th), torch.sin(th), self.qd[:, 0], self.qd[:, 1]], 1)

    def reward_and_termination(self, a):
        x, th = self.q[:, 0], self.q[:, 1]
        failed = (x.abs() > 2.4) | (wrap(th).abs() > 0.4)
        reward = 1.0 - 0.1 * x ** 2 - 0.01 * a[:, 0] ** 2
        return torch.where(failed, torch.zeros_like(reward), reward), failed, {}
