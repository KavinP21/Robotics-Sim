import pytest

torch = pytest.importorskip("torch")

from rl.ppo import PPO, PPOConfig, RunningNorm  # noqa: E402


def test_running_norm_matches_full_batch_stats():
    norm = RunningNorm(3, clip=100.0)
    data = torch.randn(1000, 3) * torch.tensor([1.0, 5.0, 0.1]) + torch.tensor([2.0, -1.0, 0.5])
    for chunk in data.split(137):
        norm.update(chunk)
    torch.testing.assert_close(norm.mean, data.mean(0), atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(norm.var, data.var(0, unbiased=False), atol=1e-4, rtol=1e-4)


class _DummyEnv:
    num_envs, obs_dim, act_dim = 3, 2, 1
    device = torch.device("cpu")


def test_gae_handles_episode_boundaries():
    cfg = PPOConfig(steps_per_env=4, gamma=0.9, lam=0.8)
    agent = PPO(_DummyEnv(), cfg)
    buf = agent.buf
    buf["rew"][:] = 1.0
    buf["val"][:] = 0.5
    buf["done"][:] = 0.0
    buf["done"][1, 0] = 1.0           # env 0 ends after step 1
    last = torch.full((3,), 2.0)
    agent._gae(last)
    # env 0, step 1: terminal, so advantage is just r - V
    assert buf["adv"][1, 0] == pytest.approx(0.5)
    # env 1, last step: bootstraps from last value
    assert buf["adv"][3, 1] == pytest.approx(1.0 + 0.9 * 2.0 - 0.5)
    # step 0 of env 0 chains into step 1
    d0 = 1.0 + 0.9 * 0.5 - 0.5
    assert buf["adv"][0, 0] == pytest.approx(d0 + 0.9 * 0.8 * 0.5)
    torch.testing.assert_close(buf["ret"], buf["adv"] + buf["val"])


@pytest.mark.slow
def test_cartpole_learns():
    from rl.train import train
    _, summary = train("cartpole", device="cpu", seed=0, iterations=100, quiet=True, stop_at_threshold=True)
    assert summary["time_to_threshold_s"] is not None
