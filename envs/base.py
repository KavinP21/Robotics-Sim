"""Batched environments on one device.

    env = make("ant", num_envs=4096, device="cuda")
    obs = env.reset()
    obs, reward, terminated, truncated, info = env.step(actions)

Everything is a tensor on `device`. Finished envs are reset inside step() with masked
writes (torch.where), so nothing in the loop syncs with the host. info["terminal_obs"]
holds the observation *before* the reset, for bootstrapping the value of time-outs.
"""

import torch

from sim.backend import Physics
from sim.model import load_model
from sim.params import SimParams


class VecEnv:
    model_path: str = ""
    max_episode_steps: int = 1000
    obs_dim: int = 0
    act_dim: int = 0

    def __init__(self, num_envs, device="cpu", backend="kernel", params=None, seed=0):
        self.num_envs = num_envs
        self.device = torch.device(device)
        self.model = load_model(self.model_path)
        self.params = params or self.default_params()
        self.physics = Physics(self.model, self.params, device=self.device, backend=backend)
        self.gen = torch.Generator(device=self.device).manual_seed(seed)

        B, m = num_envs, self.model
        f = dict(device=self.device, dtype=torch.float32)
        self.q = torch.zeros(B, m.nq, **f)
        self.qd = torch.zeros(B, m.nv, **f)
        self.ctrl = torch.zeros(B, m.nu, **f)
        self.scale = None                                    # [B, 4] when randomizing
        self.episode_step = torch.zeros(B, dtype=torch.long, device=self.device)
        self.last_action = torch.zeros(B, self.act_dim, **f)
        self.episode_return = torch.zeros(B, **f)

    # ---- things a task defines -------------------------------------------------------

    @classmethod
    def default_params(cls) -> SimParams:
        return SimParams()

    def sample_initial_state(self, n):
        """(q, qd) for n fresh episodes."""
        raise NotImplementedError

    def action_to_ctrl(self, actions):
        raise NotImplementedError

    def observe(self):
        raise NotImplementedError

    def reward_and_termination(self, actions):
        """(reward [B], terminated [B] bool, info dict of [B] tensors to log)."""
        raise NotImplementedError

    def on_reset(self, mask):
        """Hook for task state that also needs resetting (commands, timers...)."""

    # ---- shared machinery ------------------------------------------------------------

    def rand(self, *shape):
        return torch.rand(*shape, device=self.device, generator=self.gen)

    def randn(self, *shape):
        return torch.randn(*shape, device=self.device, generator=self.gen)

    def uniform(self, lo, hi, *shape):
        return lo + (hi - lo) * self.rand(*shape)

    def reset(self, mask=None):
        if mask is None:
            mask = torch.ones(self.num_envs, dtype=torch.bool, device=self.device)
        q0, qd0 = self.sample_initial_state(self.num_envs)
        m = mask[:, None]
        self.q.copy_(torch.where(m, q0, self.q))
        self.qd.copy_(torch.where(m, qd0, self.qd))
        self.episode_step.masked_fill_(mask, 0)
        self.last_action.masked_fill_(m, 0.0)
        self.episode_return.masked_fill_(mask, 0.0)
        self.on_reset(mask)
        return self.observe()

    def step(self, actions):
        actions = actions.clamp(-1.0, 1.0) if self.clip_actions else actions
        self.ctrl.copy_(self.action_to_ctrl(actions))
        self.physics.step(self.q, self.qd, self.ctrl, self.scale)
        self.episode_step += 1

        reward, terminated, log = self.reward_and_termination(actions)
        # a blown-up state ends the episode rather than poisoning the batch
        bad = ~(torch.isfinite(self.q).all(1) & torch.isfinite(self.qd).all(1))
        terminated = terminated | bad
        reward = torch.where(bad, torch.zeros_like(reward), reward)
        self.q.copy_(torch.where(bad[:, None], torch.zeros_like(self.q), self.q))
        self.qd.copy_(torch.where(bad[:, None], torch.zeros_like(self.qd), self.qd))

        self.last_action.copy_(actions)
        self.episode_return += reward
        truncated = (self.episode_step >= self.max_episode_steps) & ~terminated
        done = terminated | truncated

        terminal_obs = self.observe()
        info = {"terminal_obs": terminal_obs, "log": log,
                "episode_return": torch.where(done, self.episode_return, torch.zeros_like(reward)),
                "episode_length": torch.where(done, self.episode_step, torch.zeros_like(self.episode_step))}
        obs = self.reset(done)
        return obs, reward, terminated, truncated, info

    clip_actions = True
