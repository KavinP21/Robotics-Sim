"""PPO for batched on-device envs: GAE, clipped surrogate + clipped value loss, running
observation normalization, KL-adaptive learning rate. Everything stays on the env's device.
"""

import dataclasses
import math

import torch
from torch import nn


@dataclasses.dataclass
class PPOConfig:
    steps_per_env: int = 24          # rollout length per iteration
    epochs: int = 5
    minibatches: int = 4
    gamma: float = 0.99
    lam: float = 0.95
    clip: float = 0.2
    value_coef: float = 1.0
    entropy_coef: float = 0.005
    lr: float = 1e-3
    lr_min: float = 1e-5
    lr_max: float = 1e-2
    desired_kl: float | None = 0.01   # None: fixed lr
    max_grad_norm: float = 1.0
    hidden: tuple = (256, 128, 64)
    init_log_std: float = 0.0


class RunningNorm(nn.Module):
    """Running mean/var over everything seen so far (parallel Welford), clipped output."""

    def __init__(self, dim, clip=5.0, eps=1e-8):
        super().__init__()
        self.register_buffer("mean", torch.zeros(dim))
        self.register_buffer("var", torch.ones(dim))
        self.register_buffer("count", torch.tensor(eps))
        self.clip, self.eps = clip, eps

    @torch.no_grad()
    def update(self, x):
        b_mean, b_var, n = x.mean(0), x.var(0, unbiased=False), x.shape[0]
        delta = b_mean - self.mean
        total = self.count + n
        self.mean += delta * n / total
        self.var = (self.var * self.count + b_var * n + delta ** 2 * self.count * n / total) / total
        self.count = total

    def forward(self, x):
        return ((x - self.mean) / torch.sqrt(self.var + self.eps)).clamp(-self.clip, self.clip)


def mlp(sizes, out_scale=1.0):
    layers = []
    for i in range(len(sizes) - 1):
        lin = nn.Linear(sizes[i], sizes[i + 1])
        last = i == len(sizes) - 2
        nn.init.orthogonal_(lin.weight, out_scale if last else math.sqrt(2))
        nn.init.zeros_(lin.bias)
        layers.append(lin)
        if not last:
            layers.append(nn.ELU())
    return nn.Sequential(*layers)


class ActorCritic(nn.Module):
    def __init__(self, obs_dim, act_dim, hidden=(256, 128, 64), init_log_std=0.0):
        super().__init__()
        self.obs_norm = RunningNorm(obs_dim)
        self.actor = mlp([obs_dim, *hidden, act_dim], out_scale=0.01)
        self.critic = mlp([obs_dim, *hidden, 1], out_scale=1.0)
        self.log_std = nn.Parameter(torch.full((act_dim,), init_log_std))

    # Actions are clipped to [-1, 1] before they reach the env, so noise beyond std 1 only
    # saturates the clip. The policy gradient can't see that, and the entropy bonus then
    # inflates std without limit (G1 went from 0.45 to 16 in 1500 iterations). Cap it.
    MAX_LOG_STD = 0.0

    @property
    def std(self):
        return self.log_std.clamp(max=self.MAX_LOG_STD).exp()

    def dist(self, obs_n):
        return torch.distributions.Normal(self.actor(obs_n), self.std.expand(obs_n.shape[0], -1))

    def value(self, obs_n):
        return self.critic(obs_n)[:, 0]

    @torch.no_grad()
    def act(self, obs, deterministic=False):
        """Raw obs in, action out (used for evaluation / sim-to-sim replay)."""
        obs_n = self.obs_norm(obs)
        return self.actor(obs_n) if deterministic else self.dist(obs_n).sample()


class PPO:
    def __init__(self, env, cfg: PPOConfig):
        self.env, self.cfg = env, cfg
        self.device = env.device
        self.ac = ActorCritic(env.obs_dim, env.act_dim, cfg.hidden, cfg.init_log_std).to(self.device)
        self.opt = torch.optim.Adam(self.ac.parameters(), lr=cfg.lr)
        self.lr = cfg.lr
        T, B = cfg.steps_per_env, env.num_envs
        z = lambda *s: torch.zeros(*s, device=self.device)  # noqa: E731
        self.buf = dict(obs=z(T, B, env.obs_dim), act=z(T, B, env.act_dim), mu=z(T, B, env.act_dim),
                        logp=z(T, B), val=z(T, B), rew=z(T, B), done=z(T, B))
        self.obs = None

    # ---- rollout --------------------------------------------------------------------

    @torch.no_grad()
    def collect(self):
        """Fill the buffer; returns per-iteration stats as tensors (no host sync)."""
        env, ac, cfg, buf = self.env, self.ac, self.cfg, self.buf
        if self.obs is None:
            self.obs = env.reset()
        ep_ret = torch.zeros((), device=self.device)
        ep_len = torch.zeros((), device=self.device)
        ep_count = torch.zeros((), device=self.device)
        logs = {}
        for t in range(cfg.steps_per_env):
            ac.obs_norm.update(self.obs)
            obs_n = ac.obs_norm(self.obs)
            d = ac.dist(obs_n)
            a = d.sample()
            buf["obs"][t] = obs_n
            buf["act"][t] = a
            buf["mu"][t] = d.mean
            buf["logp"][t] = d.log_prob(a).sum(-1)
            buf["val"][t] = ac.value(obs_n)
            self.obs, r, term, trunc, info = env.step(a)
            # time-outs aren't failures: bootstrap with the value of where the episode stopped
            r = r + cfg.gamma * ac.value(ac.obs_norm(info["terminal_obs"])) * trunc.float()
            buf["rew"][t] = r
            buf["done"][t] = (term | trunc).float()
            done = term | trunc
            ep_ret += info["episode_return"].sum()
            ep_len += info["episode_length"].float().sum()
            ep_count += done.sum()
            for k, v in info["log"].items():
                logs[k] = logs.get(k, 0.0) + v.mean() / cfg.steps_per_env
        last_val = ac.value(ac.obs_norm(self.obs))
        self._gae(last_val)
        logs.update(ep_return_sum=ep_ret, ep_length_sum=ep_len, episodes=ep_count,
                    step_reward=buf["rew"].mean())
        return logs

    def _gae(self, last_val):
        cfg, buf = self.cfg, self.buf
        adv = torch.zeros_like(buf["rew"])
        next_val, running = last_val, torch.zeros_like(last_val)
        for t in reversed(range(cfg.steps_per_env)):
            nonterm = 1.0 - buf["done"][t]
            delta = buf["rew"][t] + cfg.gamma * next_val * nonterm - buf["val"][t]
            running = delta + cfg.gamma * cfg.lam * nonterm * running
            adv[t] = running
            next_val = buf["val"][t]
        buf["adv"] = adv
        buf["ret"] = adv + buf["val"]

    # ---- update ---------------------------------------------------------------------

    def update(self):
        cfg, ac = self.cfg, self.ac
        flat = {k: v.reshape(-1, *v.shape[2:]) for k, v in self.buf.items()}
        n = flat["rew"].shape[0]
        mb = n // cfg.minibatches
        stats = {"policy_loss": 0.0, "value_loss": 0.0, "entropy": 0.0, "kl": 0.0}
        self.old_std = self.ac.std.detach().clone()
        count = 0
        for _ in range(cfg.epochs):
            perm = torch.randperm(n, device=self.device)
            for i in range(cfg.minibatches):
                idx = perm[i * mb:(i + 1) * mb]
                obs, act, old_mu = flat["obs"][idx], flat["act"][idx], flat["mu"][idx]
                old_logp, old_val = flat["logp"][idx], flat["val"][idx]
                adv, ret = flat["adv"][idx], flat["ret"][idx]
                adv = (adv - adv.mean()) / (adv.std() + 1e-8)

                d = ac.dist(obs)
                logp = d.log_prob(act).sum(-1)
                ratio = torch.exp(logp - old_logp)
                pg = -torch.min(ratio * adv, ratio.clamp(1 - cfg.clip, 1 + cfg.clip) * adv).mean()
                val = ac.value(obs)
                v_clip = old_val + (val - old_val).clamp(-cfg.clip, cfg.clip)
                vloss = torch.max((val - ret) ** 2, (v_clip - ret) ** 2).mean()
                ent = d.entropy().sum(-1).mean()
                loss = pg + cfg.value_coef * vloss - cfg.entropy_coef * ent

                with torch.no_grad():
                    # exact KL(old || new) for diagonal Gaussians; std is state independent, and
                    # the old std is the one before this iteration's updates
                    std, old_std = d.stddev, self.old_std
                    kl = (torch.log(std / old_std) + (old_std ** 2 + (old_mu - d.mean) ** 2) / (2 * std ** 2)
                          - 0.5).sum(-1).mean()
                if cfg.desired_kl is not None:
                    if kl > 2.0 * cfg.desired_kl:
                        self.lr = max(cfg.lr_min, self.lr / 1.5)
                    elif kl < 0.5 * cfg.desired_kl:
                        self.lr = min(cfg.lr_max, self.lr * 1.5)
                    for g in self.opt.param_groups:
                        g["lr"] = self.lr

                self.opt.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(ac.parameters(), cfg.max_grad_norm)
                self.opt.step()
                stats["policy_loss"] += pg.detach()
                stats["value_loss"] += vloss.detach()
                stats["entropy"] += ent.detach()
                stats["kl"] += kl
                count += 1
        return {k: v / count for k, v in stats.items()}

    def state_dict(self):
        return {"ac": self.ac.state_dict(), "opt": self.opt.state_dict(), "lr": self.lr,
                "cfg": dataclasses.asdict(self.cfg)}

    def load_state_dict(self, sd):
        self.ac.load_state_dict(sd["ac"])
        self.opt.load_state_dict(sd["opt"])
        self.lr = sd["lr"]
